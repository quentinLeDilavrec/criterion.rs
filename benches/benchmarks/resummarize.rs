//! Example: benchmarking with prepared inputs, and regenerating the summary with `--resummarize`.
//!
//! Some benchmarks need an expensive, stateful preparation to build their input, and the
//! throughput used in the summary can only be known once that input exists. This example
//! benchmarks a few routines over several generated snapshots and shows how to
//!
//! - prepare the input lazily, only for benchmarks that are not filtered out, with
//!   [`BenchmarkGroup::bench_with_input_prepared`] (setting the throughput from the prepared input),
//! - choose the throughput from the command line (`--throughput`),
//! - save a copy of the group summary under a name describing the selection of the benchmarks
//!   (`BenchmarkGroup::finish_with_alt_summary_save`),
//! - regenerate the summary of a previous run without running anything, with `--resummarize`.
//!
//! # Usage
//!
//! ```text
//! # 1. Run the benchmarks and generate the summary.
//! cargo bench --bench bench_main -- resummarize_example
//!
//! # 2. Later, regenerate the summary (e.g. with another throughput) from the saved results.
//! cargo bench --bench bench_main -- resummarize_example --resummarize --throughput nonzero
//! ```
//!
//! # Migrating from the previous `resummarize` hack
//!
//! | before                                              | now                                              |
//! |-----------------------------------------------------|--------------------------------------------------|
//! | `c.resummarize` (public field)                      | `c.is_resummarize()`                             |
//! | `group.only_resumarize(id)`                         | `group.only_resummarize(id)`                     |
//! | `--resummarize` forced `BenchmarkFilter::RejectAll` | `--resummarize` selects `Mode::Resummarize`, the filter works as in a normal run |
//!
//! In `--resummarize` mode no routine is ever run, whichever benchmark function you call. The saved
//! results are looked up by benchmark ID (group, function and parameter), so the IDs must be the
//! same as in the run that saved them. The throughput is not saved: it is only used to present the
//! summary, so you can set a different one than in the original run (see `--throughput` above), but
//! you have to set one if you want the summary to show throughputs at all.
//! `only_resummarize` is only an optimization to skip the preparation that is not needed to compute
//! the throughput, so you do not have to call it if your preparation is cheap.
use criterion::measurement::Measurement;
use criterion::{criterion_group, BatchSize, BenchmarkGroup, BenchmarkId, Criterion, Throughput};
use std::convert::Infallible;
use std::fmt;
use std::hint::black_box;
use std::str::FromStr;
use std::time::Duration;

/// What is reported as the amount of work done per iteration, chosen with `--throughput`.
#[derive(Clone, Copy)]
enum ThroughputKind {
    /// The number of values in the snapshot.
    Size,
    /// The number of non-zero values in the snapshot, it requires the snapshot itself.
    NonZero,
}

impl FromStr for ThroughputKind {
    type Err = Infallible;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(match s {
            "nonzero" => ThroughputKind::NonZero,
            // `--throughput` was not given
            _ => ThroughputKind::Size,
        })
    }
}

impl fmt::Display for ThroughputKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ThroughputKind::Size => "size",
            ThroughputKind::NonZero => "nonzero",
        })
    }
}

impl ThroughputKind {
    fn of(self, snapshot: &[u64]) -> u64 {
        match self {
            ThroughputKind::Size => snapshot.len() as u64,
            ThroughputKind::NonZero => snapshot.iter().filter(|&&x| x != 0).count() as u64,
        }
    }
}

/// A named source of snapshots.
struct Input {
    name: &'static str,
    len: usize,
}

/// Stateful generator of snapshots, each call to [`Workspace::next_snapshot`] yields the next one.
///
/// It stands for any expensive and stateful preparation (parsing, loading, caching, ...).
/// It is deterministic, so that a resummarization recomputes the throughputs of the original run.
#[derive(Default)]
struct Workspace {
    generation: u64,
}

impl Workspace {
    fn next_snapshot(&mut self, len: usize) -> Vec<u64> {
        self.generation += 1;
        let mut state = self.generation.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                // about a third of the values are zero
                if state >> 62 == 0 {
                    0
                } else {
                    state >> 32
                }
            })
            .collect()
    }
}

/// A function to benchmark.
struct Routine {
    name: &'static str,
    run: fn(&[u64]) -> u64,
}

const ROUTINES: [Routine; 3] = [
    Routine {
        name: "sum_loop",
        run: |data| {
            let mut sum = 0u64;
            for &x in data {
                sum = sum.wrapping_add(x);
            }
            sum
        },
    },
    Routine {
        name: "sum_iter",
        run: |data| data.iter().fold(0u64, |acc, &x| acc.wrapping_add(x)),
    },
    Routine {
        name: "sum_chunks",
        run: |data| {
            data.chunks(64)
                .map(|c| c.iter().fold(0u64, |acc, &x| acc.wrapping_add(x)))
                .fold(0u64, u64::wrapping_add)
        },
    },
];

fn resummarize_example(c: &mut Criterion) {
    // Read what is needed from `c` first, the group borrows it mutably.
    let only_summarize = c.is_resummarize();
    let Ok(throughput_kind) = c
        .get_throughput_kind()
        .unwrap_or_default()
        .parse::<ThroughputKind>();

    let mut group = c.benchmark_group("resummarize_example");

    // Selection of what to benchmark, used to avoid cluttering the summary.
    let depth = 3; // number of consecutive snapshots per input
    let take_routines = ["sum_iter", "sum_chunks"]; // an empty list accepts all
    let inputs = [
        Input {
            name: "small",
            len: 1 << 10,
        },
        Input {
            name: "medium",
            len: 1 << 14,
        },
        Input {
            name: "large",
            len: 1 << 18,
        },
    ];
    // The alternative location of the summary describes this selection.
    let alt_name = format!(
        "{}_{throughput_kind}_{}",
        take_routines.join("_"),
        inputs.len()
    );

    for input in &inputs {
        for routine in &ROUTINES {
            if !take_routines.is_empty() && !take_routines.contains(&routine.name) {
                continue;
            }
            // The workspace is stateful: restart from the same state for each benchmark so that
            // the n-th snapshot, and so its throughput, is always the same.
            let mut workspace = Workspace::default();
            if only_summarize {
                only_set_throughput(
                    &mut group,
                    &mut workspace,
                    input,
                    routine,
                    throughput_kind,
                    depth,
                );
            } else {
                prep_and_bench(
                    &mut group,
                    &mut workspace,
                    input,
                    routine,
                    throughput_kind,
                    depth,
                );
            }
        }
    }
    group.finish_with_alt_summary_save(&alt_name);
}

/// Resummarization needs the IDs of the original run, and the throughputs to present in the summary.
///
/// The routine is not run, and so nothing is needed to run it. Here we still need the snapshots to
/// compute the throughput, but a real benchmark would also skip other costly preparations here.
fn only_set_throughput<M: Measurement>(
    group: &mut BenchmarkGroup<'_, M>,
    workspace: &mut Workspace,
    input: &Input,
    routine: &Routine,
    throughput_kind: ThroughputKind,
    depth: usize,
) {
    for i in 0..depth {
        let snapshot = workspace.next_snapshot(input.len);
        let throughput = throughput_kind.of(&snapshot);
        eprintln!("set throughput of {}/{} at {throughput}", input.name, i);
        group.throughput(Throughput::Elements(throughput));
        group.only_resummarize(BenchmarkId::new(
            routine.name,
            format!("{}/{i}", input.name),
        ));
    }
}

/// Prepares the snapshots lazily and benchmarks the routine on them.
///
/// The preparation is skipped by criterion when the benchmark is filtered out (e.g. by the
/// `FILTER` argument), and the throughput can depend on the prepared value.
fn prep_and_bench<M: Measurement>(
    group: &mut BenchmarkGroup<'_, M>,
    workspace: &mut Workspace,
    input: &Input,
    routine: &Routine,
    throughput_kind: ThroughputKind,
    depth: usize,
) {
    for i in 0..depth {
        group.bench_with_input_prepared(
            BenchmarkId::new(routine.name, format!("{}/{i}", input.name)),
            workspace,
            |group, workspace| {
                let snapshot = workspace.next_snapshot(input.len);
                group.throughput(Throughput::Elements(throughput_kind.of(&snapshot)));
                snapshot
            },
            |b, &(_, snapshot)| {
                b.iter_batched(
                    || snapshot.clone(),
                    |snapshot| black_box((routine.run)(&snapshot)),
                    BatchSize::LargeInput,
                );
            },
        );
    }
}

criterion_group!(
    name = benches;
    config = Criterion::default()
        .sample_size(10)
        .warm_up_time(Duration::from_millis(100))
        .measurement_time(Duration::from_millis(200));
    targets = resummarize_example
);
