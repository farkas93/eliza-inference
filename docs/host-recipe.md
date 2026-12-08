# Reconcile a host from its recipe

The checked-in host profile in `configs/hosts/` selects the stack TOML, and its
enabled service entries select the desired profiles in `configs/profiles/`.
Those files are the setup recipe; model weights, virtual environments, local
credentials, and the installed Slurm host state remain on the machine.

```bash
./scripts/setup reconcile --check
./scripts/setup reconcile
```

`--check` does not install, start, stop, or rewrite services. In inference mode
it sends the existing small smoke-test requests, including an actual STT audio
request, and reports each missing component, profile mismatch, and failure. In
training mode it checks the scheduler advertisement and does not expect the
inference services to be running. Its exit status is nonzero when the selected
recipe is not ready. The normal command repairs missing prerequisites, selected
runtime/model files, the CLI launcher, and managed control-helper drift, then
verifies the result. It preserves an existing launcher from another checkout.
It does not cancel Slurm jobs or switch a healthy training host to inference.

The STT recipe constrains PyAV below 19 until faster-whisper releases its PyAV 19
compatibility fix. Installation also decodes a small WAV so an importable but
incompatible audio decoder is not mistaken for a working STT runtime. A service's
process or `/health` status alone does not test transcription; `--check` does.

Managed service starts record a fingerprint of their selected profile, resolved
runtime settings, and launch source. After a pull or configuration change, setup
reloads only affected services under the lifecycle lock. Services started before
this receipt existed are refreshed once so their running recipe is known.

When the control helper changed after a pull, setup refreshes the recorded
root-owned helper and missing Slurm command links under the lifecycle lock without
reprovisioning Slurm. The
installed REST URL, effective memory capacity, token, and mode/restore state are
preserved. A stale daemon from the same checkout is reloaded under the same
lifecycle lock. Unmanaged or changed host files and a daemon pointing to another
checkout are reported rather than overwritten.

If a failed transition was restoring inference, reconciliation resumes its saved
snapshot. The controller starts the larger model first, checks each restored
service, and continues restoring independent services after a failure. A saved
process that remains unhealthy is restarted once. The phase stays `failed` until
all saved services pass; the error reports the actual STT server response. The
snapshot is never discarded to make a check pass.

If llama.cpp needs rebuilding, reconciliation uses the host lifecycle lock,
pauses and snapshots managed inference services, builds without pulling a new
llama.cpp revision, and restores those exact profiles. It refuses to do this in
training mode. A failure leaves the saved snapshot available for recovery.
An unchanged source checkout is reused only when the server binary reports the
same revision; the installer verifies that revision again after a build.
Model export is optional until `MODELS_BUCKET` is configured; when configured,
the worker's converter, quantizer, Git access, and revision are checked. No
model-storage prefix is required by this host recipe. Dagster and its storage
configuration live outside this host; this check does not certify that a model
publication sensor is deployed or can discover the exporter's object paths.

The reconciler currently supports the standard llama.cpp, faster-whisper,
Piper, and Vocode stack recipes. Other configured backends and the optional
separately pinned MTP runtimes are reported explicitly rather than declared ready.
Host settings such as storage credentials and a non-default Slurm URL
remain site-specific. Direct Python dependency ranges are defined once under
`configs/runtime/` and checked against each installed environment. Some model
profiles use unpinned upstream revisions, and version ranges are not exact pins:
the report shows installed versions, but this is not yet a byte-for-byte
dependency/model lockfile.

On a first installation the selected installers may request sudo, download model
weights and packages, and compile llama.cpp. A normal rerun reuses components that
already pass their checks; it is not a request to upgrade every runtime.
