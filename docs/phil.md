# PHIL parameters (`phil-rs`, a separate project)

Detailed design for parameter handling. The top-level plan is [PLAN.md](../PLAN.md); the
CLI around it (subcommand resolution, argument classification) is PLAN §5.

DIALS programs have dozens of nested parameters, and PHIL is how users already express
them. quicken uses PHIL syntax and parameter names wherever the parameter exists in DIALS.

---

## 1. phil-rs as an independent project

**phil-rs stays an independent repository and crate.** It has a second, earlier-planned
consumer: a Rust `dials` executable (`dials import`, `dials find_spots`, …) that parses and
validates arguments in milliseconds and then hands off to Python. Both consumers need the
same core, so phil-rs must stay **application-agnostic**:

- **No quicken dependencies.** Domain types (`experiment_list`, `reflection_table`,
  `space_group`, `unit_cell`) are registered by the consumer through a `TypeRegistry`
  trait. quicken registers real loaders. The `dials` front end registers lightweight
  checks such as "file exists and has a plausible extension".
- **Masters loaded at runtime, not only embedded.** The `dials` front end will load master
  PHIL dumped from the Python programs (like `all_dials.phil`, split per program and cached).
  quicken embeds its own with `include_str!`. Same API either way.
- **Output of the merged, validated parameters** as PHIL text (what
  `libtbx.phil` will re-parse on the Python side) and as JSON. This is the hand-off format
  to Python, and it is also what quicken stores in provenance.
- **Optional features:** `serde` (typed extraction; quicken needs it, the front end may
  not) and `diagnostics` (pretty error rendering).
- **Shared CLI pieces, possibly:** both executables want the same fuzzy subcommand
  resolution (`dials fs` / `quicken fs`) and the same positional-argument classification
  (file / `.phil` / `key=value`). These could live in phil-rs behind a `cli` feature, or
  in a tiny separate crate. Decide when the `dials` front end starts. Until then, keep
  them in a self-contained `quicken::cli` module with no quicken-specific dependencies, so
  moving them out is mechanical.

**quicken may change phil-rs freely.** It can rewrite the parse tree, change the API,
replace the grammar or restructure the crate, whenever quicken's needs call for it. phil-rs
has no other users yet, so there is no compatibility to preserve. The only constraint is
**logical separation**: changes are made and committed in the phil-rs repo as
general-purpose PHIL features, and nothing in phil-rs may reference quicken, dxtbx models
or file formats. quicken-specific parameter definitions, structs and type registrations
live in quicken. The submodule pointer moves whenever quicken needs a newer phil-rs.

---

## 2. State (M0.5 done, 2026-11-27)

phil-rs was rewritten as a port of `libtbx.phil` (the earlier rust-peg grammar is gone):

- **Tokeniser and parser** follow `libtbx.phil.tokenizer` and `parser.collect_objects`
  line by line. Values are whitespace-delimited words that keep their quote style and
  source span (`3,3`, `20.`, `*auto 3d` stay single words), and the `!` disable marker is
  kept on scopes, definitions and attributes. The earlier bugs (number tokenising, dropped
  `!`, unquoted writer) are fixed by construction.
- **Writer** (`show`) is byte-identical to libtbx `as_str` at every attributes level
  (0–3) and expert level (none, 0–2) on both corpora, including quoting, attribute
  wrapping and the canonical `.type` text (`float(value_min=0, allow_none=True)`).
- **Extraction** gives the same value as libtbx's converters for every definition of both
  corpora (9,397 definitions), including failures.
- The differential harness is phil-rs `tools/libtbx_compare/compare.sh` (needs
  `libtbx.python`). **Zero differences** on `all_dials.phil` and `all.phil`. A Rust test
  (`tests/corpus_parse.rs`) checks both corpora parse and round-trip without libtbx.

Known, deliberate libtbx behaviours that phil-rs reproduces: `int(allow_none=False)` is
written as `int`, which reads back as `allow_none=True` (the writer is not idempotent);
attributes written with `!.name` are ignored. Not implemented: `$variable` substitution,
`include file`, and Python-module includes (replaced by the named-scope registry, §3).

## 3. Architecture: three stages, each with its own error type

1. **Syntax** (`syntax`, `tokenizer`): text → a *raw* tree of scopes, definitions,
   includes and `.key = words` attributes. Every word carries a `Span` and its quote style.
   The only errors are structural, with libtbx's message text. Unknown attribute names
   parse as raw attributes and are rejected in stage 2.
2. **Lowering** (`lower`, `types`): raw tree → typed `Scope`. Parses `.type` expressions,
   converts attribute values (bool variants, expert_level), checks names, and splits dotted
   names into nested scopes as libtbx `adopt` does. It collects **all** errors
   (`Vec<Diagnostic>`). Pretty rendering (`annotate-snippets`/`miette`) is not added yet.
3. **Semantics:** `fetch` (merge sources into the master, choices and `.multiple`),
   `command_line` (suffix-score interpretation), `extract` (typed `Value` tree, serde
   `Deserializer` behind the `serde` feature, `Auto<T>`), `include` (named-scope registry
   for `include scope`), `json`, `help`. User files and `key=value` arguments go through
   stages 1–2, then are fetched against the master; definitions that match nothing are
   reported (§6).

The split also means a user parameter file and a master definition share one grammar,
differing only in their stage-2/3 rules.

---

## 4. How quicken code defines and consumes parameters

There are two routes to the same master; the derive route is the goal.

*Route A, text master (implemented; kept for the Python front end):* quicken's masters
live in `crates/quicken/src/params/` (`find_spots.phil` + `find_spots.rs`), with the
frozen DIALS path lists (`dials_<program>.paths`) used for §6.

1. A command embeds a master PHIL string (`include_str!("find_spots.phil")`). Where a
   parameter exists in DIALS, copy its text from DIALS so names, defaults and help match.
2. Extract the merged tree into `#[derive(Deserialize)]` structs through a **serde
   `Deserializer` over the extracted PHIL tree**: scopes become structs, `.multiple` becomes
   `Vec`, `None` becomes `Option`, and choices become enums. `Auto` becomes an explicit
   `enum Auto<T>` wrapper (DIALS uses it heavily, e.g. `min_spot_size = Auto`).
3. A unit test per command checks the master and struct are in sync.

*Route B, derive macro (goal; a `phil-derive` proc-macro crate in the phil-rs repo):*

```rust
#[derive(Phil)]
/// Parameters for the dispersion threshold.
struct Dispersion {
    /// Gain of the detector
    #[phil(default = 1.0, min = 0.0)]
    gain: f64,
    #[phil(default = [3, 3], expert_level = 1)]
    kernel_size: [u32; 2],
    #[phil(default = Auto)]
    min_spot_size: Auto<u32>,
    algorithm: Algorithm,          // enum → .type = choice, default marked by #[phil(default)]
}
```

- The macro generates the master tree, emitted as PHIL text (`-c`, docs, the Python
  hand-off) **and** as the typed extraction, so struct and master can't drift apart.
- Doc comments become `.help`. Field types map to PHIL types (`f64` → `float`,
  `Option<T>` → `allow_none`, `Vec<T>` → `floats/ints/strings`, enums → `choice`,
  `Vec<Struct>` → `.multiple` scope). Attributes cover `expert_level`, `alias`, `caption`,
  `short_caption`, `style` and `deprecated`.
- Nested structs become scopes. `#[phil(flatten)]` and `#[phil(include = Other)]` replace
  `include scope`, so shared blocks (e.g. the spotfinder scope used by several commands)
  are a Rust type reused across commands.
- Tests per derived type: generated text parses with phil-rs **and** `libtbx.phil`, and
  defaults extract to `Default::default()`.

Sequencing: build stages 1–3 and route A first, because the derive macro targets their
data model. Once the derive exists, port quicken's commands to it. Keep route A for loading
masters at runtime (the Python front end).

---

## 5. `--help` and parameter display

Make help readable, not a PHIL dump:

- `quicken fs --help` prints the usage line, input forms, program flags, and a **parameter
  table**: one row per definition visible at the current expert level, with columns
  `parameter` (the shortest unique suffix, full path on `-v`), `type`, `default`, `help`
  (first sentence, wrapped to the terminal width).
- `--help -e 1|2|…` adds expert parameters. `--help <pattern>` filters rows by path
  substring (`quicken fs --help sigma`). A scope heading row groups each block.
- `-c` / `--show-config` still prints the effective PHIL (with `-a` attribute levels), for
  copying into files.
- Table rendering lives in phil-rs (a `help` feature), so the Python front end gets the same
  table. Terminal-width detection and colour come from the caller: phil-rs takes a width
  and the text to put around each element (`HelpStyle`), and keeps every line within the
  width. Below about 85 columns the help moves under each row instead of a column.
- In quicken the table is each subcommand's clap `after_long_help`, so
  `quicken help <command>` shows it too, styled with clap's header/literal/placeholder/valid
  colours (stripped when not a terminal or `NO_COLOR` is set). The width is `$COLUMNS`,
  else the terminal's, at most 120, as clap wraps. `-h [pattern]` is quicken's own flag
  (clap's takes no value); it rebuilds the table with the pattern, `-e` and `-v`.

---

## 6. Unsupported DIALS parameters and provenance

**DIALS parameters quicken doesn't implement:** recognise them by name but reject them.
Ship a frozen list of DIALS parameter paths per program, so we can say "known DIALS
parameter, not supported by quicken". That's better than "unknown parameter", and avoids
silently ignoring a parameter the user expected to take effect. The list starts with
`find_spots`' `per_image_statistics` — the per-image table stays quicken's own `output.hits`
output, kept separate from the DIALS feature — and `force_2d`, which does nothing in
`dials.find_spots` and makes little sense for rotation data.

Effective parameters are logged at startup (`-c` prints them and exits) and stored in the
output provenance: a `/provenance` group at the root of the `.refl` HDF5 file. DIALS'
decoder only reads `/dials`, so it ignores this group (verify when the writer lands).
