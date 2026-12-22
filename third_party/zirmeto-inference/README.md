# Zirmeto Inference sources

This is a source snapshot from `codemyriad/zirmeto-inference` at
`ff910fdb9b050b2f626ceac2ca7a8ef231ed7c95`.
The offline speech engine builds from these files and the pinned
transcribe.cpp archive. App builds need no access to the shared
repository.

The packaged worker targets Linux x86-64 with optional Vulkan. It
applies the x86-64 patch followed by the compact word timing patch.
The build checks compact word times against the full timing calculation
with the patched aligner. The synthetic inputs need no model. None of
the test programs are installed. The two OpenCL test sources and their
header keep the standalone CMake tests buildable.
They do not require an OpenCL driver or enable that backend in the app.

## Refreshing the source

From this directory on Linux, set `INFERENCE` to the shared checkout
and `REVISION` to the full commit ID. Review the paths in
[sources.sha256](sources.sha256) for changes to the build inputs.
Only copy those paths. Keep generated models, reports and development
files out of the application repository and source archives.

```bash
set -euo pipefail
test -s sources.sha256
mapfile -t paths < <(cut -c67- sources.sha256)
(( ${#paths[@]} > 0 )) || exit 1
# Add new inputs explicitly, for example paths+=(cpu/new-kernel.h).
for path in "${paths[@]}"; do
  [[ "$path" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_/-]*[.](c|cpp|h|cmake|patch|py|sh|txt)$ ]] || exit 1
done
stage=$(mktemp -d)
git -C "$INFERENCE" archive "$REVISION" -- "${paths[@]}" | tar -xf - -C "$stage"
(cd "$stage" && sha256sum "${paths[@]}") > "$stage/sources.sha256"
(cd "$stage" && tar -cf - sources.sha256 "${paths[@]}") | tar -xf -
sha256sum --check --strict sources.sha256
```

Update the revision here and review the diff, including file names,
permissions and checksums. Remove any retired paths and the temporary directory
after checking the copy.
