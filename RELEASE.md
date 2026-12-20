# Release Process

This document describes how to publish a new release of `ctt`.

## Prerequisites

- Push access to `trunk`.
- A crates.io API token with publish rights for all workspace crates, configured for cargo
  (`cargo login` or a credential provider).
- `gh` CLI installed and authenticated.
- A signing key configured for jj and for git.
- Cargo 1.90 or newer, for `cargo publish --workspace`.

## Steps

This document uses `X.Y.Z` for the new version and `vPREVIOUS` for the last release tag. Pick the
version with cargo semver rules. A breaking change needs a minor bump while the major version
is 0.

### 1. Sync the checkout

```bash
jj git fetch
jj new trunk@origin
gh run list -w ci.yml -b trunk -L 1
```

The CI run must pass on the commit at `trunk@origin`.

The prebuilt ISPC binaries are rebuilt only by the manual `build-ispc.yml` workflow. This command
shows the ISPC source changes since the last release:

```bash
jj log -r 'vPREVIOUS..trunk@origin & files("crates/ctt-bc7enc-rdo/ispc" | "crates/ctt-intel-texture-compressor/ispc")'
```

If it shows a change that is not only whitespace, run `build-ispc.yml` on `trunk`, then start
again at step 1. See [docs/prebuilt-binaries.md](docs/prebuilt-binaries.md).

### 2. Update CHANGELOG.md

- In the Table of Contents, add `- [vX.Y.Z](#vXYZ)` below the `Unreleased` entry. The anchor is
  the version without dots, for example `#v020`.
- Below `## Unreleased`, add a `## vX.Y.Z` heading and a `Released YYYY-MM-DD` line. All
  existing Unreleased entries are then in the new section.
- In the `## Diffs` section, change the `Unreleased` link to compare from `vX.Y.Z`, and add
  `- [vX.Y.Z](https://github.com/cwfitzgerald/ctt/compare/vPREVIOUS...vX.Y.Z)` below it.

### 3. Update Cargo.toml

- Set `version` in `[workspace.package]` to `X.Y.Z`.
- If the major or minor version changed, update the `version` of the `ctt*` and
  `ispc-build-utils` entries in `[workspace.dependencies]`.
- Run `cargo update -w` to update `Cargo.lock`.

### 4. Commit and check

```bash
jj commit -m "Release vX.Y.Z"
cargo nextest run --workspace
cargo test --doc --workspace
cargo publish --workspace --dry-run
```

Some tests read `CARGO_PKG_VERSION`, for example the KTX2 `KTXwriter` metadata, so the version
bump can break them. The dry run packages and builds every crate as crates.io will see it. Cargo
refuses to package uncommitted changes, so commit first. To fix a failure, edit in `@`, run
`jj squash`, and do the checks again.

### 5. Sign, tag, and push

```bash
jj sign -r @-
jj bookmark set trunk -r @-
jj git push -b trunk
git tag -s vX.Y.Z -m vX.Y.Z "$(jj log -r trunk --no-graph -T commit_id)"
git push origin vX.Y.Z
```

Sign the commit before you move `trunk`, because jj does not sign immutable commits. `jj tag set`
cannot sign tags, so use git for the tag.

If `trunk@origin` moved after step 1, the push fails. Rebase the release commit onto
`trunk@origin` and do step 4 again.

### 6. Wait for publish.yml

The tag push starts `.github/workflows/publish.yml`. It runs CI on the tag, builds the CLI and
C API binaries for every target with attestations, and makes the GitHub release with them.

```bash
gh run watch "$(gh run list -w publish.yml -b vX.Y.Z -L 1 --json databaseId --jq '.[0].databaseId')" --exit-status
```

If the run is not listed yet, wait a few seconds and try again. Do not go to step 7 until the run
passes, because a crates.io publish cannot be undone.

### 7. Publish to crates.io

`publish.yml` does not publish to crates.io.

```bash
cargo publish --workspace
```

Cargo publishes the crates in dependency order and waits for each crate to be in the index
before it publishes the crates that use it. It skips `xtask` and `regen-test-data`, which are
`publish = false`. The default `prebuilt` feature links the static libraries in each prebuilt
crate's `bins/`, so `ispc` is not necessary.

### 8. Set the release notes

`publish.yml` fills the GitHub release with a generated list of pull requests. Replace it with the
changelog section:

```bash
awk '/^## vX\.Y\.Z$/{f=1;next} /^## /{f=0} f' CHANGELOG.md | sed '/^Released [0-9]/d;/./,$!d' \
  | gh release edit vX.Y.Z --notes-file -
```

### 9. Verify

- [ ] The crates are on crates.io: https://crates.io/crates/ctt/X.Y.Z
- [ ] docs.rs built the docs: https://docs.rs/crate/ctt/X.Y.Z
- [ ] The GitHub release has the CLI and C API binaries:
      https://github.com/cwfitzgerald/ctt/releases/tag/vX.Y.Z
