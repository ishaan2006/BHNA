# E2 frozen interface contract (coordinator, 2026-12-03)

Supersedes the API sketches in E2-MODEL/E2-LOOP/E2-CLI where they differ. Changes only via coordinator.
Python: `/Users/ishaandixit/interesting_project/.venv/bin/python`, run with `PYTHONPATH=$PWD`.
Canonical artifacts (not in git): `/Users/ishaandixit/interesting_project/bhna/checkpoints/`.

## Facts already verified
- Parent: `checkpoints/phase1_general_seed{S}.pt`, load with `bhna.io.load_legacy_phase1_checkpoint(path, seed=S)`;
  payload keys include `config` (use THIS config, not configs/bhna_v1.yaml) and `model_state_dict`.
- E1 masks: `results/e1_final/selection.json["selected_masks_by_seed"][S]` -> `mask_path`, `mask_sha256`.
  File is a dict `{"U","G1","G2"}` of bool tensors shape [160]; counts 64/48/48, disjoint.
- Atomic encoding: `bhna.data.encode_sample(x, op, p, 6, zeros(B,4))`, target `bhna.data.apply_op(op, x, p)`,
  params `bhna.data._sample_params(n, 4, 0.25, gen)`, R² `bhna.data.compute_r2(y_true, y_pred)` (truth first).
- Freeze check: `bhna.freeze.capture_parent_state`, `assert_parent_state(module, snapshot, masks=..., stage=...)`.
- Anchor: `bhna.anchor.CanonicalInterfaceAnchor(dim=64, seed=S)`.
- Domain: ops 0,1,2 -> "G1"; ops 3,4,5 -> "G2" (DECISIONS 4).
- Private slice of op k: substrate units `[160+40k, 200+40k)` (S{k+1}_priv).

## bhna/specialists.py
```python
OP_DOMAIN: dict[int, str] = {0:"G1",1:"G1",2:"G1",3:"G2",4:"G2",5:"G2"}
PRIVATE_WIDTH = 40
def private_slice(op: int) -> tuple[int, int]            # (160+40*op, 200+40*op)

class Specialist(nn.Module):
    def __init__(self, substrate: BHNASubstrate, masks: Mapping[str, Tensor], op: int, seed: int,
                 *, copy_fraction: float = 0.5, outgoing_scale: float = 0.1): ...
    substrate: BHNASubstrate      # the passed instance; Specialist takes ownership and edits ONLY private rows/cols
    anchor: CanonicalInterfaceAnchor   # dim 64, seed=seed, frozen
    op: int; seed: int; domain: str; private_start: int; private_end: int
    active_mask: buffer float32 [512]  # 1 on U ∪ G_domain (indices < 160 from masks) and on private slice; count 152
    source_units: buffer int64 [20]    # general units copied into the first 20 private units
    def allowed_masks(self) -> dict[str, BoolTensor]   # keys are self.named_parameters() names
    def latent(self, encoded) -> Tensor                # h_A [B,64]: stem, then each layer with active_mask; alpha_V/H must be 0
    def forward(self, encoded) -> Tensor               # readout(h_A) [B,4]
    def forward_with_anchor(self, encoded) -> tuple[Tensor, Tensor]  # (readout(h_A), anchor(h_A))
    def active_counts(self) -> tuple[int, int, int]    # (active_params, total_params, active_flops) via substrate.count_params / count_active_flops on active_mask
```
Initialization (under no_grad, CPU `torch.Generator().manual_seed(seed*1_000_003 + 97*op + 13)`):
- candidates = indices where U or masks[domain] is true; `source_units = candidates[randperm(len)[:20]]` (sorted not required, stored as-is).
- For each layer, for i in 0..19, j = private_start+i, s = source_units[i]: `W1[j]=W1[s]`, `b1[j]=b1[s]`, `W2[:,j]=outgoing_scale*W2[:,s]`.
- For j in private_start+20 .. private_end-1: `W1[j] ~ U(-1/sqrt(d_model), 1/sqrt(d_model))`, `b1[j]=0`,
  `W2[:,j] ~ outgoing_scale * U(-1/sqrt(d_substrate), 1/sqrt(d_substrate))`; same generator, layer order.
  Draw order (amended after E2-REVIEW, matches implementation): randperm for source_units first; then per layer in
  order, one W1 block [20,64] followed by one W2 block [64,20] from the same generator. Copies consume no randomness.
- Validation: masks has exactly U/G1/G2 bool [160]; op in 0..5; substrate.d_substrate==512, general_end==160; alpha_V==alpha_H==0.
Freezing:
- requires_grad False on input_stem, readout, every layer.norm, V_FFN, H_FFN, alpha_V, alpha_H, anchor.
- requires_grad True on each layer W1, b1, W2; call `substrate.set_trainable_mask(private one-hot float [512])`.
- allowed_masks: for each layer l, `substrate.layers.{l}.W1` bool [512,64] true on private rows; `.b1` [512] private;
  `.W2` [64,512] true on private columns. No other keys (absent == fully frozen).

## bhna/specialist_training.py
```python
CHECKPOINT_EPOCHS = (5, 10, 15, 25, 40)
def make_atomic_stream(op: int, seed: int, split: str, n: int) -> tuple[Tensor, Tensor]   # CPU (encoded[n,26], y[n,4])
def train_one(model, op: int, seed: int, device, on_checkpoint, resume=None, *,
              log=print, _test_config: Mapping | None = None) -> list[dict]
```
- Streams: generator seed `seed*1_000_003 + {"train":80_000,"val":81_000,"eval":82_000}[split] + 101*op`;
  x = randn(n,4,generator=g), then p = _sample_params(n,4,0.25,g). Sizes: train 60000, val 4000, eval 4000.
- Shuffle: per-epoch `torch.Generator().manual_seed(seed*1_000_003 + 83_000 + 101*op + epoch)`, randperm(n_train).
- AdamW(params with requires_grad, lr=0.003, weight_decay=0.0); CosineAnnealingLR(T_max=epochs, eta_min=0); batch 256; MSE loss; 40 epochs.
- Register grad hooks multiplying by allowed_masks (remove handles before return).
- Parent snapshot: `capture_parent_state(model)` BEFORE loading `resume` (fresh Specialist frozen coords == parent).
- Resume mapping: model_state_dict, optimizer_state_dict, scheduler_state_dict, epoch -> continue at epoch+1.
- After the first optimizer step of this call: assert_parent_state(..., stage="first update"). At every checkpoint epoch: assert again.
- At epoch in checkpoint epochs (`_test_config` may override `epochs`, `n_train`, `n_eval`, `checkpoints`):
  eval mode, no_grad; metrics = {val_atomic_r2, eval_atomic_r2, val_atomic_mse, anchored_norm (mean per-example L2
  norm of anchor output on val), train_loss (mean batch loss this epoch), lr, freeze_check: {"first_update": True,
  "checkpoint": True}}; state = {model_state_dict, optimizer_state_dict, scheduler_state_dict, epoch};
  call `on_checkpoint(epoch, metrics, state)`; append metrics+epoch to returned list.
- `log(str)` once per epoch: epoch, train_loss, lr, elapsed seconds.

## scripts/03_train_specialists.py
- Args: `--seed S --op O` (single job) or `--all` (every seed 0..4 × op 0..5 sequentially, skipping complete ones);
  `--checkpoint-dir` (default ROOT/checkpoints/phase3), `--results-dir` (default ROOT/results/e2),
  `--parent-dir` (default ROOT/checkpoints), `--device auto|cpu|mps` (auto -> mps if available), `--queue` (default ROOT/campaign/queue).
- `torch.set_num_threads(1)`. Admission: `AdmissionQueue(queue, max_jobs=1, threads_per_job=1)`; `acquire(owner=..., job_id=f"e2_s{S}_o{O}_{int(time.time())}")`;
  log lines to stdout and `queue.log_path(jid)`; `finish(jid, "succeeded"|"failed", detail)` in finally.
- Verify mask sha256 against selection.json; load parent via load_legacy_phase1_checkpoint; `BHNASubstrate(payload["config"])`, `load_state_dict(strict=True)`.
- Checkpoint `checkpoint-dir/seed{S}/op{O}/ep{E}.pt` via `bhna.io.save_checkpoint(path, {**state, "seed","op","epoch","mask_sha256","metrics","source_units"}, config=config, parent_checkpoint=parent_path)`.
- Result `results-dir/seed{S}_op{O}_ep{E}.json` via `make_run_record(experiment_id="bhna_v1_e2", phase="phase3_specialists", arm=f"op{O}", atomic_r2=None, ...)`
  + metrics flattened: seed, op, epoch, val_atomic_r2, eval_atomic_r2, val_atomic_mse, anchored_norm, train_loss, freeze_check,
  mask_sha256, checkpoint_path, checkpoint_sha256; then `write_run_record`.
- Resume: latest existing ep*.pt -> `load_checkpoint(path, config=config, parent_checkpoint=parent_path)` -> resume. Any existing checkpoint
  missing its result JSON gets its JSON (re)published from the stored metrics. Never overwrite an existing checkpoint. If ep40 and all 5 JSONs exist: report complete, exit 0.
- git_sha: `git rev-parse --short HEAD` (fallback "unknown").
