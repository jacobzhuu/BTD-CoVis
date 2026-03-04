# Working agreements for Codex (DDSP -> BTD-CoVis migration)

## Source of truth
- Treat `ToDoList.md` as the only spec. Implement C0..C8 in order.
- Do NOT introduce Hydra/RecBole/MIND/Adressa/experiments/ timestamps assumptions.

## Hard repo constraints (must not break)
- Entry point stays `SELFRec.py` (3 stages).
- Config format stays `conf/*.conf` with `key=value` and `OptionConf` parsing.
- Data format stays `dataset/<dataset>/{train,test}.txt` (no timestamps/sessions).
- Attack plugin contract must be honored:
  - file: `model/attack/<AttackName>.py`
  - class: `<AttackName>` (same as file)
  - method: `poisonDataAttack(self, recommender)` (or no-arg if recommenderModelRequired=False)
  - poison output must be discoverable by `SELFRec._resolve_poison_data_path()` OR set `self.latest_poison_path`
  - `self.target_item` must be set (list)
- Do NOT break existing log keys used by `scripts/summarize_paper_repro.py`.

## Implementation rules
- Implement BTD-CoVis exactly per ToDoList formal definition:
  - directed co-vis graph with `covis.max_distance` and `pos_weight(t)`
  - budgets must be written to `budget_realized.json` (with injected_pairs EXACT)
  - outputs must follow the agreed paths under `dataset/poison/...` and `runs/<run_id>/...`
- Preserve item_id vs internal item_index mapping rules; poison file must write item_id.

## Delivery rules
- Work in small commits: one commit per ToDoList section (C1, C2, ...).
- After each section:
  - run the minimal acceptance commands from ToDoList
  - add artifacts and a short CHANGELOG note
  - ensure no regression to DDSP baseline.

## Safety
- Prefer read-only inspection commands.
- Ask before installing new dependencies; if needed, keep them minimal and document them.