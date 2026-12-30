# Versions

A released version is frozen: the same version and seed always give the same rows. Eval and
training results should name the version they used, so results from different times can be
compared.

## Rules

- Each release is a git tag `v<version>` on `main`, equal to `pyproject.toml` `[project].version`
  and `reasoning_gym.__version__`.
- Anything that changes generated rows goes into the next version, never into a released one:
  template wording (including native review fixes), task code, word or sentence data, the export
  format, the default task set or licence scope.
- Changes that do not change rows (docs, checks, the wording harness itself) do not need a new
  version.
- The export manifest records `package_version` and `git_commit`; `read_export(verify=True)`
  refuses rows written by another version or commit.

## Released

| Version | Commit | What |
|---|---|---|
| `v0.2.0` | `e869368` | First frozen state: wording model-drafted and model-checked, 1 file natively reviewed (`basic_arithmetic`, it). |
