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

## 2. Starting point and known bugs

**Starting point: `/Users/nickd/dials/phil/phil-rs`.** I checked it:

- The committed `HEAD` builds and passes its 83 tests.
- It accepts the full `all_dials.phil` corpus (31.6k lines covering 69 DIALS programs at
  attribute level 3) and `all.phil` (cctbx-wide) without a parse error.
- The grammar is a single rust-peg parser that already handles the *structure* of many
  PHIL quirks: continued quoted strings, `\` line escapes, comments inside values, dotted
  definitions, inline options, and `call=` with arguments.
- The uncommitted `QuoteStateTracker` refactor in its working tree is **abandoned**
  (decided). It was an attempt to fix writer quoting by guessing after the fact which
  strings need quotes. That approach is unreliable because the parser had already thrown
  away the original quoting. The fix is to keep each token's quote style from the parser
  (below).

**Differential test against `libtbx.phil` (2026-11-26).** I parsed both corpus files with
`libtbx.phil` and with phil-rs, then compared every definition's path and value. Scripts:
phil-rs `tools/libtbx_compare/`, with the corpora in `tests/corpus/` and a Rust test that
both parse (`tests/corpus_parse.rs`). The scripts compare phil-rs's regenerated PHIL with
the original; until the writer is fixed that regenerated text doesn't re-parse with
libtbx, so they currently fail on that side.

| Corpus | Definitions (libtbx / phil-rs) | Findings |
|---|---|---|
| `all_dials.phil` | 2088 / 2088, same paths | **28 values tokenised wrongly** (all DIALS-relevant): `3,3` → `3 ,3`, `20.` → `20 .`, `1. 0. 0.` → `1 . 0 . 0 .`, and choices `*auto 3d flat3d 2d` → `*auto 3 d flat3d 2 d`, which breaks the choice itself. |
| `all.phil` | 7309 / 7326; paths diverge at index 363 | The `!` disable marker is parsed then **discarded**, so disabled scopes and definitions (`!name {…}`, `!a=b`) become active. Also `d=1 1/2` → `1 1 /2` (the same tokeniser bug). |

Root causes:
1. **Tokenising:** the grammar tries `number()` before `string()` with no word-boundary
   check, so a word that starts with a number is split. PHIL values are
   **whitespace-delimited words** (plus quoted strings). Numbers have no meaning at the
   syntax level; type conversion belongs in stage 2.
2. **Disable marker dropped:** `("!" _*)?` is matched but not recorded. It must be a flag
   on the node (and on options: `!.help`).
3. **Writer (`to_philstr`):** values are written unquoted, so words containing `;`, `{`,
   `}`, `#`, whitespace or quotes are misread on re-parse (e.g. `f="1;1/2"`,
   `template = "{prefix}_…"`). The `.type =` keyword is dropped entirely and the type is
   printed with Rust `Debug` (`Other("choice")`); phil-rs must write `.type`, like every
   attribute, back as valid PHIL. Explicit `None` attributes are replaced by defaults
   (`.optional = None` → `True`), and `.style` is written empty. The regenerated text is
   not valid PHIL, so round-trip tests against `libtbx.phil` fail. That is how these bugs
   went unnoticed.

A simpler grammar that mirrors `libtbx.phil.tokenizer` probably fixes 1 and 2 by design:
a word tokeniser (quoted / unquoted words, with spans and quote style) and a small
structural parser over the tokens.

So the syntax layer is a **usable starting point with real bugs**. Its test cases and
corpus are worth more than its grammar. Remaining gaps:

| Gap in phil-rs | Needed for quicken |
|---|---|
| Tokeniser splits numbers from words; `!` discarded; writer doesn't quote | Word-based tokeniser; disabled flag on nodes; writer that re-emits original quoting and synthesises quotes only for new values. **Differential tests against `libtbx.phil` on both corpora** (paths, values, attributes, disabled state), run wherever DIALS is installed. |
| `.type` is stored as unparsed text (`DefinitionType::Other`) | A type registry: `bool int float str path choice ints floats strings words`, with `size`, `value_min/max` and `allow_none`, plus application-registered domain types (corpus has `experiment_list` ×64, `reflection_table` ×38, `space_group`, `unit_cell`). |
| Values are `Vec<String>`; quoting is lost | Keep tokens with quote status and source span, so that `None`/`Auto` stay distinct from `"None"` and choice `*` markers survive. |
| No source spans | Errors that point at file:line:col of the user's `.phil` or the command-line argument. |
| Errors via `String::leak()` into rust-peg's `&'static str`. Root cause: validation runs *inside* grammar actions (`{? Ok(DefinitionOptions::from_phil(o)?) }`) | Split parsing from validation (§3). The grammar never fails for semantic reasons, so it never needs dynamic messages. |
| No semantics | **fetch/merge** (master + files + command line, with `.multiple` scope instances), **command-line interpretation** (unique path-suffix match: `sigma_strong=4` → `spotfinder.threshold.dispersion.sigma_strong`; ambiguity is an error listing candidates), **extract** to typed Rust, **show/diff** at expert/attribute levels. |
| `include scope x.y` refers to Python modules | Named-scope registry in Rust. quicken masters are written to need few includes. |
| Definition expert-level filter is inverted (`expert_level > def_level` hides) | Show items with `level <= requested`. The scope branch is already correct. |

---

## 3. Architecture: three stages, each with its own error type

1. **Syntax (rust-peg):** text → a *raw* tree of scopes, definitions, includes and
   `.key = tokens` options. Every node and token carries a `Span`; tokens keep quote style.
   No interpretation and no `{? }` actions, so the only errors are peg's own
   expected-token errors. Unknown option keywords parse as raw options, to be rejected in
   stage 2 with a proper message. This is the phil-rs grammar minus its `from_phil` calls.
2. **Lowering/validation (plain Rust):** raw tree → typed `MasterScope`. This stage parses
   `.type` expressions (`float(value_min=0, allow_none=True)`), converts option values
   (bool variants, expert_level), validates defaults against types, and resolves includes
   from the registry. It collects **all** errors (`Vec<Diagnostic { span, message, notes }>`)
   instead of stopping at the first. Render diagnostics with `annotate-snippets` or
   `miette`.
3. **Semantics:** merge user sources into the master, interpret the command line, extract
   into structs, and show/diff output. User files and `key=value` arguments go through
   stage 1, then get validated against the *master* (not lowered as masters).

The split also means a user parameter file and a master definition share one grammar,
differing only in their stage-2/3 rules.

---

## 4. How quicken code defines and consumes parameters

There are two routes to the same master; the derive route is the goal.

*Route A, text master (first, and kept for the Python front end):*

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
  table. Terminal-width detection and colour come from the caller.

---

## 6. Unsupported DIALS parameters and provenance

**DIALS parameters quicken doesn't implement:** recognise them by name but reject them.
Ship a frozen list of DIALS parameter paths per program, so we can say "known DIALS
parameter, not supported by quicken". That's better than "unknown parameter", and avoids
silently ignoring a parameter the user expected to take effect. The list starts with
`find_spots`' `per_image_statistics` — the per-image table stays quicken's own `--hits`
output, kept separate from the DIALS feature — and `force_2d`, which does nothing in
`dials.find_spots` and makes little sense for rotation data.

Effective parameters are logged at startup (`-c` prints them and exits) and stored in the
output provenance: a `/provenance` group at the root of the `.refl` HDF5 file. DIALS'
decoder only reads `/dials`, so it ignores this group (verify when the writer lands).
