# ML commands & workflows

Practical, copy-pasteable commands for the machine-learning side of the project.
The bulk of this concerns **lerobot** (dataset recording, policy training locally and
on Modal, and evaluation). The **targeting & visual servoing** models at the bottom are a
separate, non-lerobot pipeline.

> Older scratch notes live in [useful_commands.md](useful_commands.md). Prefer this file;
> reach for that one only if something here is missing.

---

## Environment

Torch that currently works with nvidia driver 580 / RTX 5090:

```bash
pip install --force-reinstall \
  torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 torchcodec==0.6.0 \
  --index-url https://download.pytorch.org/whl/cu129
```

---

# lerobot

## Recording datasets

```bash
python -m nf_robot.ml.lerobot.stringman record \
  --robot_id=lan \
  --server_address=ws://localhost:4245 \
  --repo_id=naavox/grasping_dataset_c
```

Recording against the local telemetry stack (mediamtx streams) and building datasets
from a recipe are documented in [useful_commands.md](useful_commands.md) — they haven't
changed.

### Recording across two LAN machines (no cloud relay)

Recording quality suffers if the CPU is fully loaded. You can split that load across two machines on the same LAN, but they must have about a 0.3Gbps link between them. In other words, wired ethernet. Wifi has proven to be insuficient in average conditions.

run `stringman-headless` on one (the robot host) and `lerobot.stringman record` on
another, with **no cloud relay** in between.

By default `stringman-headless` binds both its telemetry websocket (port 4245) and all of
its local mjpeg video streams to `127.0.0.1`, so they're only reachable on the robot host.
Pass `--bind_address` to expose them to the LAN.

On the **robot host**, start headless bound to its LAN IP (find it with `ip addr` / `hostname -I`):

```bash
python -m nf_robot.host.observer --bind_address=192.168.1.50
# or bind all interfaces with --bind_address=0.0.0.0
```

On the **record machine**, point `--server_address` at that IP:

```bash
python -m nf_robot.ml.lerobot.stringman record \
  --robot_id=lan \
  --server_address=ws://192.168.1.50:4245 \
  --repo_id=naavox/grasping_dataset_c
```

The observer advertises each video feed's URL using the same `--bind_address`, so the
record machine automatically pulls the mjpeg streams from the robot host — no extra
configuration needed. `eval` works the same way.

> ⚠️ **Security:** the local control channel is **unauthenticated** — its only protection
> is the default loopback bind. Setting `--bind_address` to a LAN IP or `0.0.0.0` lets
> anyone on the network drive the robot and view its cameras. Only do this on a trusted
> network. The authenticated alternative is the token-gated telemetry stack described
> next.

### Recording through the telemetry relay (token-gated, production)

You can also run a session from a remote machine with the `nf-robot` package installed,
connecting to your robot over the network through the telemetry relay at neufangled.com.
This is the authenticated path — access is gated by a single-use **stream ticket**.

Requirements:

- The robot must be **bound to an account** on neufangled.com using the **Bind** action in
  the run menu.
- The robot must be running with **`--telemetry_env=production`** — this path works only
  through the relay at neufangled.com.
- You'll need your **robot id** and a **remote stream token (ticket)**:
  - The robot id comes from the config file, or from the URL when viewing the control panel.
  - The stream ticket comes from the run menu: **Calibration and Maintenance → Get Stream
    Ticket**. Tickets are single-use — generate a fresh one for each session.

To record a dataset:

```bash
python -m nf_robot.ml.lerobot.stringman record \
  --robot_id=YOUR_ROBOT_ID \
  --server_address=wss://neufangled.com \
  --remote_stream_token=YOUR_STREAM_TICKET \
  --repo_id=naavox/grasping_dataset
```

To evaluate a trained policy, use `eval` and pass the policy's repo id with `--policy_id`:

```bash
python -m nf_robot.ml.lerobot.stringman eval \
  --robot_id=YOUR_ROBOT_ID \
  --server_address=wss://neufangled.com \
  --remote_stream_token=YOUR_STREAM_TICKET \
  --policy_id=naavox/grasping_act_policy
```

Running the same client from a Docker container (e.g. the cloud record image) works
identically — see the container commands in [useful_commands.md](useful_commands.md).

## Training

All training uses `lerobot-train`. Below is one example per policy type. Run them
**locally**; to run the same thing on Modal see [Training on Modal](#training-on-modal).

Conventions used throughout:
- `--policy.repo_id` is where the trained policy is pushed on the Hub.
- `--policy.push_to_hub=true` pushes checkpoints as they are saved.
- `--save_freq` controls how often a checkpoint is written under
  `<output_dir>/checkpoints/<step>/pretrained_model/`.

### Plain multitask DiT

The standard, publicly-loadable DiT. Uses the built-in CLIP vision encoder.

```bash
lerobot-train \
  --dataset.repo_id=naavox/simple_grasp_224 \
  --dataset.root=datasets/simple_grasp_224 \
  --output_dir=./outputs/dit-grasp-1/training \
  --steps=30000 \
  --dataset.image_transforms.enable=true \
  --dataset.image_transforms.max_num_transforms=3 \
  --policy.type=multi_task_dit \
  --policy.device=cuda \
  --policy.horizon=64 \
  --policy.n_action_steps=32 \
  --policy.objective=flow_matching \
  --policy.timestep_sampling_strategy=beta \
  --policy.timestep_sampling_alpha=1.5 \
  --policy.timestep_sampling_beta=1.0 \
  --policy.timestep_sampling_s=0.999 \
  --policy.num_integration_steps=100 \
  --policy.integration_method=euler \
  --policy.sigma_min=0.0 \
  --policy.repo_id="naavox/dit-grasp-1" \
  --policy.push_to_hub=true \
  --trackio.enable=false \
  --tolerance_s=0.001 \
  --save_freq=5000 \
  --batch_size=92
```

### Multitask DiT with the experimental dino fork

Same as above plus a DINOv3 vision encoder and patch-token cross-attention. These
options **only exist in the `nhnifong/lerobot` fork** (they are not in the public
release), so a checkpoint trained with them requires the fork to load.

Add these two flags to the plain-DiT command:

```bash
  --policy.vision_encoder_name=facebook/dinov3-vitb16-pretrain-lvd1689m \
  --policy.use_visual_cross_attention=true \
```

Full example (larger images, smaller batch to fit the bigger encoder):

```bash
lerobot-train \
  --dataset.repo_id=naavox/move_clutter_combined_384 \
  --dataset.root=/media/nhn/nfdrive/datasets/move_clutter_combined_384/ \
  --output_dir=./outputs/dit-dino-3/training \
  --steps=30000 \
  --dataset.image_transforms.enable=true \
  --dataset.image_transforms.max_num_transforms=3 \
  --policy.type=multi_task_dit \
  --policy.device=cuda \
  --policy.vision_encoder_name=facebook/dinov3-vitb16-pretrain-lvd1689m \
  --policy.use_visual_cross_attention=true \
  --policy.horizon=64 \
  --policy.n_action_steps=32 \
  --policy.objective=flow_matching \
  --policy.timestep_sampling_strategy=beta \
  --policy.timestep_sampling_alpha=1.5 \
  --policy.timestep_sampling_beta=1.0 \
  --policy.timestep_sampling_s=0.999 \
  --policy.num_integration_steps=100 \
  --policy.integration_method=euler \
  --policy.sigma_min=0.0 \
  --policy.repo_id="naavox/dit-dino-3" \
  --policy.push_to_hub=true \
  --trackio.enable=false \
  --tolerance_s=0.001 \
  --save_freq=5000 \
  --batch_size=44
```

> **Fork vs public compatibility.** A checkpoint trained on the fork carries fork-only
> config fields (`use_visual_cross_attention`, `cross_attention_dropout`,
> `visual_token_pos_embedding`, `keep_cls_in_conditioning`, `aux_heads`) and the public
> lerobot refuses to load such a `config.json`. Modal now defaults to the public release
> (see [`--lerobot_ref`](#training-on-modal)), so this only happens when you deliberately
> pass a fork commit. If you did, but with `use_visual_cross_attention=false`, the model
> is byte-for-byte a public DiT — just delete those five keys from `config.json` and
> `train_config.json` and the public release will load it.

### pi05

```bash
lerobot-train \
  --dataset.repo_id=naavox/grasp_v \
  --policy.type=pi05 \
  --policy.pretrained_path=lerobot/pi05_base \
  --output_dir=./outputs/pi_grasp_v \
  --job_name=pi05_training \
  --policy.repo_id=naavox/pi_grasp_v \
  --policy.compile_model=true \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --policy.freeze_vision_encoder=true \
  --policy.train_expert_only=true \
  --policy.use_relative_actions=false \
  --policy.device=cuda \
  --trackio.enable=false \
  --steps=20000 \
  --batch_size=32
```

### SmolVLA

First build a local copy of `smolvla_base` with `max_state_dim` expanded to fit our
43-dim `observation.state` (the `state_proj` input is zero-padded from 32 to 64,
preserving pretrained behavior at init):

```bash
python src/nf_robot/ml/lerobot/expand_smolvla_state_dim.py \
    --source lerobot/smolvla_base \
    --output_dir models/smolvla_base_state64 \
    --max_state_dim 64
```

Then train from that local checkpoint:

```bash
lerobot-train \
  --policy.path=models/smolvla_base_state64 \
  --policy.repo_id=naavox/g224_smolvla \
  --dataset.repo_id=naavox/merged_224 \
  --rename_map='{"observation.images.gripper_camera": "observation.images.camera1"}' \
  --output_dir=outputs/train/my_smolvla \
  --job_name=my_smolvla_training \
  --policy.device=cuda \
  --trackio.enable=false \
  --steps=20000 \
  --batch_size=64
```

### JEPA

Fine-tunes `lerobot/VLA-JEPA-Pretrain`. Re-inits the action encoder/decoder and state
encoder, and renames our camera keys to the ones JEPA expects.

```bash
lerobot-train \
  --policy.path=lerobot/VLA-JEPA-Pretrain \
  --policy.repo_id=naavox/jepa-3 \
  --policy.freeze_qwen=true \
  --policy.pre_snap_gripper_action=false \
  --policy.binarize_gripper_action=false \
  --policy.reinit_modules='["model.action_model.action_encoder", "model.action_model.action_decoder", "model.action_model.state_encoder"]' \
  --policy.gripper_dim=4 \
  --dataset.repo_id=naavox/move_clutter_rect \
  --dataset.root=/media/nhn/nfdrive/datasets/move_clutter_rect/ \
  --output_dir=./outputs/jepa-3/training \
  --dataset.image_transforms.enable=true \
  --dataset.image_transforms.max_num_transforms=3 \
  --rename_map='{"observation.images.gripper_camera": "observation.images.image", "observation.images.anchor_camera_0": "observation.images.exterior_1_left", "observation.images.anchor_camera_1": "observation.images.exterior_2_left"}' \
  --trackio.enable=false \
  --steps=30000 \
  --save_freq=5000 \
  --batch_size=320 \
  --num_workers=12
```

## Training on Modal

Any `lerobot-train` command above can run on Modal cloud GPUs. The wrapper
[`lerobot/train_modal.py`](lerobot/train_modal.py) forwards all lerobot args unchanged
and adds Modal-only flags (`--gpu_type`, `--timeout_hours`, `--detach`, `--lerobot_ref`,
`--hf_secret`). See its module docstring for the full list.

**To convert a local command to a Modal command:**

1. Replace `lerobot-train` with `python src/nf_robot/ml/lerobot/train_modal.py`.
2. Point `--output_dir` at a path under `/multitask_dit_data/` — that is the Modal
   Volume (`multitask_dit_data`), and it's the only place checkpoints survive after the
   job ends.
3. Drop `--dataset.root` and `--policy.device` — the dataset is pulled from the Hub and
   the GPU is selected by `--gpu_type`.
4. The default installs the **public** lerobot from PyPI, so checkpoints load on the
   public release. Add `--lerobot_ref <commit>` only when you want the dino fork (see the
   compatibility note above).

Copyable skeleton — paste any policy's flags into the middle:

```bash
python src/nf_robot/ml/lerobot/train_modal.py \
  --lerobot_ref public \
  --gpu_type H200 \
  --timeout_hours 24 \
  --detach true \
  --output_dir /multitask_dit_data/<run_name> \
  --dataset.repo_id=naavox/<dataset> \
  --policy.repo_id="naavox/<model>" \
  --policy.push_to_hub=true \
  --trackio.enable=false \
  --save_freq=5000 \
  --num_workers=10 \
  --batch_size=<n> \
  --steps=<n> \
  <...all the --policy.* flags for the chosen policy type...>
```

Concrete plain-DiT run:

```bash
python src/nf_robot/ml/lerobot/train_modal.py \
  --lerobot_ref public \
  --dataset.repo_id=naavox/move_clutter_rect \
  --output_dir /multitask_dit_data/tidy_modal_14 \
  --steps=60000 \
  --dataset.image_transforms.enable=true \
  --dataset.image_transforms.max_num_transforms=3 \
  --policy.type=multi_task_dit \
  --policy.horizon=64 \
  --policy.n_action_steps=32 \
  --policy.objective=flow_matching \
  --policy.timestep_sampling_strategy=beta \
  --policy.timestep_sampling_alpha=1.5 \
  --policy.timestep_sampling_beta=1.0 \
  --policy.timestep_sampling_s=0.999 \
  --policy.num_integration_steps=100 \
  --policy.integration_method=euler \
  --policy.sigma_min=0.0 \
  --policy.repo_id="naavox/dit-move" \
  --policy.push_to_hub=true \
  --trackio.enable=false \
  --batch_size=400 \
  --tolerance_s=0.001 \
  --save_freq=5000 \
  --num_workers=10
```

Monitor a detached job:

```bash
modal app logs lerobot-train
# or open https://modal.com/apps/lerobot-train
```

### Resuming a Modal run

Checkpoints persist on the volume at
`/multitask_dit_data/<run_name>/checkpoints/last/pretrained_model/`. Resume by pointing
`--config_path` at that checkpoint's `train_config.json` and setting `--resume=true`. It
picks up the same `output_dir`, optimizer state, and step count from the checkpoint.

```bash
python src/nf_robot/ml/lerobot/train_modal.py \
  --lerobot_ref public \
  --resume=true \
  --config_path=/multitask_dit_data/tidy_modal_14/checkpoints/last/pretrained_model/train_config.json
```

Use the **same `--lerobot_ref`** you trained with, or the resumed model architecture
won't match the checkpoint. To train further than the original target, raise `--steps`
on the resume command.

### Pulling a snapshot from Modal and uploading to Hugging Face

`--policy.push_to_hub=true` already uploads checkpoints during training. Do this
manually when you want a specific snapshot from the volume — e.g. the run finished, was
interrupted, or you want a mid-training step.

1. **List the checkpoints on the volume:**

   ```bash
   modal volume ls multitask_dit_data tidy_modal_14/checkpoints
   ```

2. **Download the newest step's `pretrained_model` dir.** `last` is a symlink that
   `modal volume get` won't follow, so name the numbered step. Create the destination
   directory *first* — `modal volume get` collapses a directory download into a single
   file if the destination doesn't already exist:

   ```bash
   mkdir -p ./dit-move-030000
   modal volume get multitask_dit_data \
     tidy_modal_14/checkpoints/030000/pretrained_model \
     ./dit-move-030000
   ```

   The files land under `./dit-move-030000/pretrained_model/` (config.json,
   model.safetensors, train_config.json, and the pre/post-processor files).

3. **Upload the contents to the Hub.** Use `hf` (the old `huggingface-cli` is dead).
   Do **not** pass `.` as the third positional arg — omit it to target the repo root:

   ```bash
   hf upload naavox/dit-move ./dit-move-030000/pretrained_model --repo-type=model
   ```

   To replace a single file (e.g. after editing `config.json`), pass the file and its
   path-in-repo explicitly:

   ```bash
   hf upload naavox/dit-move ./dit-move-030000/pretrained_model/config.json config.json --repo-type=model
   ```

## Evaluation locally as a seperate process

```bash
python -m nf_robot.ml.lerobot.stringman eval \
  --robot_id=lan \
  --server_address=ws://localhost:4245 \
  --policy_id=naavox/grasp_remote_act \
  --dataset_id=naavox/grasping_dataset
```

## Evaluation on Modal

For policies too big for the local GPU. [`lerobot/eval_modal.py`](lerobot/eval_modal.py)
runs the same `lerobot.stringman eval` loop in a Modal container: the policy loads on a
cloud GPU, and the container connects **out** to the relay for the control channel and
pulls the camera feeds over RTSP/TCP from `media.neufangled.com`. Nothing needs to be
reachable from Modal, so this works exactly like a local remote-relay eval — including
pressing start from the robot's control panel.

Same prerequisites as a local relay session: the robot bound to your account, running
with `--telemetry_env=production`, plus a fresh single-use stream ticket.

```bash
python src/nf_robot/ml/lerobot/eval_modal.py \
  --policy_id naavox/neu-298-fastwam-test \
  --server_address wss://neufangled.com \
  --robot_id YOUR_ROBOT_ID \
  --remote_stream_token YOUR_STREAM_TICKET
```

Notes:

- **The local working tree is what runs.** `src/nf_robot` is mounted into the container
  rather than pip-installed, so edits to `lerobot/stringman.py` take effect on the next
  launch with no publish step.
- **GPU sizing.** The default `--gpu_type L40S` (48 GB) is the smallest sensible card for
  FastWAM: ~26 GB of resident weights (the 12 GB MoT DiT, the 11.4 GB UMT5-XXL text
  encoder and the 2.8 GB Wan VAE, all bf16), which rules out the 24 GB tier. Latency, not
  memory, is the reason to go bigger — each action chunk costs 10 denoising steps through
  a 6B MoT, so try `--gpu_type H100` if the control loop falls behind. Smaller policies
  (ACT, DiT, SmolVLA) run on `--gpu_type L4`.
- **First run is slow.** FastWAM pulls ~26 GB of weights on a cold start. They land in the
  `hf_cache` Modal Volume mounted at `~/.cache/huggingface`, so later runs skip it.
- **Stream tickets are single-use.** Get a fresh one per launch; a container restart burns
  the one you passed.
- `--lerobot_extras` defaults to `dataset,fastwam,multi_task_dit`. Add the extra for your
  policy type (`xvla`, `smolvla`, `vla_jepa`, …) if you eval one of those; changing it
  rebuilds the cached image layer.

---

# Targeting & visual servoing models

These are **not** lerobot policies — they're standalone regression models with their own
training tooling. Targeting is `ortho_target`, which reads the orthographic floor
projection; grasping is `visual_servoing`, which drives the gripper down onto an object.
`people` finds people's feet and the operator in the anchor cameras
([people/readme.md](people/readme.md)).
See each module's docs for its distill/train/evaluate workflow.

Push trained weights to the Hub (PUSH TO PROD):

```bash
hf upload naavox/targeting models/ortho_target.pth ortho_target.pth
hf upload naavox/visual_servo models/visual_servo.pth visual_servo.pth
```

## Backbone

Both `ortho_target` and `visual_servoing` default to `facebook/dinov2-with-registers-base`,
which is ungated and Apache-2.0. It is a /14 model, so input sizes have to be multiples
of 14: ortho trains at 448 and visual servoing at 448x252, and both defaults already say
so. Nothing to pass.

They share one frozen trunk in the observer (`dino_trunk.py`), keyed by backbone id, so
running two models on different backbones costs a second copy of it.