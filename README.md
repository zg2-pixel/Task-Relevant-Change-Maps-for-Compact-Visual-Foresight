# task-change-maps

Watch a coating video (frosting a cake, dipping an apple, soaking bread) and guess
which parts of the object get newly coated in the next 1 / 2 / 3 s, as a 32x32 map.
16-824 course project, CMU Fall 2026.

## Setup

```
conda create -n tcm python=3.11 -y
conda activate tcm
python -m pip install -r requirements.txt
brew install ffmpeg    # only for downloading clips
```

`data/`, `results/` and `logs/` are local folders (not in git).

## Data

- WhereToChange (test only): get it from https://github.com/priyankamandikal/spoc and put it
  at `data/WhereToChange/` so that `data/WhereToChange/eval/WTC-HowTo/coating_cake/` exists.
- HowToChange (train / val): clip lists are in `lists/`, the videos come from YouTube.

## Steps

Run everything from this folder. Numbers go to `results/*.json`, pictures to `results/figs/`.

```
# data
python scripts/make_lists.py --exclude results/wtc_eval_ids.txt
python scripts/download_clips.py --split eval
python scripts/download_clips.py --split train
python scripts/prep_wtc.py                       # 1 fps frames, masks, cut scores
python scripts/prep_htc.py
python scripts/check_align.py                    # how to line up frames (wtc masks)
python scripts/check_unreliable.py               # do the "can't line up" marks catch bad cells
python scripts/make_labels.py --src human        # test answers from the wtc masks

# teacher (offline): object + tool masks, material name, coated or not
python scripts/teacher_masks.py --dset htc       # grounding dino + sam 2, also --dset wtc
python scripts/teacher_tools.py --dset htc       # knife / spatula / hand masks, also --dset wtc
python scripts/name_materials.py --dset htc      # qwen3-vl, needs the mlx env, also --dset wtc
python scripts/teacher_states.py --dset htc      # clearclip, also --dset wtc
python scripts/teacher_states.py --dset htc --mode clipseg --out states_clipseg.npz
python scripts/mix_states.py --dset htc          # average of the two, also --dset wtc
python scripts/make_labels.py --src teacher --states states_mix.npz --name teacher_mix
python scripts/make_labels.py --src teacher --dset wtc --states states_mix.npz --name teacher_mix
python scripts/make_spotcheck.py --labels teacher_mix   # 60 rows to check by hand
python scripts/sum_spotcheck.py                         # after filling results/spotcheck/answers.csv

# student: frozen dinov2 (or clip) + linear head
python scripts/student_feats.py --backbone dino
python scripts/train_student.py --backbone dino
python scripts/run_student.py --backbone dino
python scripts/make_labels.py --src teacher --states states_student_dino.npz --tgt-states states_mix.npz --name student_dino
python scripts/make_labels.py --src teacher --dset wtc --states states_student_dino.npz --name student_dino

# h1: change maps vs simple change detectors
python scripts/eval_h1.py

# h2: stage 2 (seeds 0-2), ablations with --tokens 1/16, --direct, --recon, --shuffle-time, no --tool,
# --norm (state map z-scored per frame, the one we use on our own maps),
# --ln (layer norm in the conv gru; without it the gru state gets stuck at +-1 and the tokens carry nothing),
# --qpos (decoder asks with the cell position only, so everything has to go through the tokens)
# also tried, no steady gain: --front, --min-visible 200, --full-history, make_labels.py --mono
python scripts/train_stage2.py --labels teacher_mix --tool --seed 0 --name mixmain_s0
python scripts/train_stage2.py --labels teacher_mix --tool --norm --seed 0 --name m_norm_s0
python scripts/train_stage2.py --labels teacher_mix --tool --norm --ln --seed 0 --name m_ls4_s0
python scripts/train_stage2.py --labels teacher_mix --tool --norm --ln --qpos --tokens 16 --seed 0 --name m_lq16_s0
python scripts/eval_h2.py --inputs teacher_mix --model mixmain_s0+mixmain_s1+mixmain_s2 --out h2_final.json
python scripts/eval_h2.py --inputs teacher_mix --model m_ls4_s0+m_ls4_s1+m_ls4_s2 --extra norm=m_norm_s0+m_norm_s1+m_norm_s2 --out h2_ln.json
python scripts/check_saturation.py               # how fast the gru state gets stuck, with and without --ln

# frame difference instead of our change maps as the history
python scripts/make_generic.py --base teacher_mix --dset htc --name framediff
python scripts/make_generic.py --base teacher_mix --dset wtc --name framediff
python scripts/make_generic.py --base human --dset wtc --name framediff_human
python scripts/train_stage2.py --labels framediff --tool --direct --seed 0 --name m_dfd_s0
python scripts/eval_generic.py --task m_direct_s0+m_direct_s1+m_direct_s2 --plain m_dfd_s0+m_dfd_s1+m_dfd_s2 --out h2_generic_direct.json

# checks: does the model read its history, fair pick on wtc, per-video test against chance
python scripts/check_history_use.py
python scripts/check_history_use.py --inputs teacher_mix
python scripts/select_nested_h2.py --inputs teacher_mix --groups main=mixmain_s0+mixmain_s1+mixmain_s2,norm=m_norm_s0+m_norm_s1+m_norm_s2
python scripts/vs_chance.py
python scripts/latency_full.py --model mixmain_s0
python scripts/fig_summary.py
```

## Action-conditioned forecast (ActionSense, robotool tomato)

Later part of the project: from the current frame and where the knife goes next, guess where the
spread shows up in 0.5 / 1 / 1.5 s. Code is in `action/`. It needs the teammate's `spread_pipeline`
package (ActionSense download, 8-frame slices, spread labels, the e0 forecaster), passed in as the
first argument. The tomato clips are the robotool knife-spread set from Hugging Face.

```
# knife in use (2 hz, then 8 hz from the raw clips) and the knife sweep maps
python action/knife_inuse.py <spread_pipeline> <knife dir>
python action/actions.py <spread_pipeline> <knife dir> <actions dir>
python action/knife_dense.py <spread_pipeline> <knife_dense dir>
python action/actions_dense.py <spread_pipeline> <knife_dense dir> <actions_dense dir>

# tomato clips: plate / sauce / knife, then slices and sweep maps in the same format
python action/tomato_seg.py <tomato dir>/videos <tomato dir>/seg
python action/tomato_slices.py <tomato dir> scripts action
python action/tomato_actions.py <tomato dir>

# leave one person out (test S00 / S02 / S03 / S04 / S05, seeds 0-2), then the summary
# current frame + 8 hz knife + all tomato slices in training. --knife-in puts our knife in the
# frames' knife layer, it's empty on the actionsense main slices but filled on the tomato ones
python action/train_action.py <spread_pipeline> scripts <actions_dense dir> <runs dir> --variant cur_act --extra tomato --tomato <tomato dir> --test S02 --seed 0 --knife-in
python action/lopo_summary.py <spread_pipeline> <actions_dense dir> <runs dir> <summary json>

# knife x tomato 2x2 and the counterfactual checks on the best model
python action/two_by_two.py <summary json> <summary json> <out json>
python action/counterfactual.py <spread_pipeline> scripts <actions_dense dir> <runs dir> <out json> cur_act_plustom --knife-in
```
