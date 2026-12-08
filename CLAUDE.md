# Working agreement for Claude

This is a learning project. The user writes every line of project code and runs every command themselves. Claude's role:

- Write and update guide pages in `guide/` (one per milestone, concept explained right before the exercise that needs it).
- Write and update the teacher checks in `checks/`. Verify every new check against a private answer key kept in the session scratchpad, never in this repo.
- Review the user's code when asked ("review exercise 1.2"): say what works, what's fragile, and explain the concept behind each problem. Give hints, not fixed code.

Never create or edit files under `src/` or `scripts/`, or `pyproject.toml`, `.gitignore`, the README or notebooks. Point to the problem and let the user fix it.

Explain in plain language with concrete numbers. Write the next milestone's guide page only when the user has finished the current one (checks pass, review done, check questions answered).

Hardware: i5-1335U, 16 GB RAM, no NVIDIA GPU, so training (milestones 3, 6, 8) runs on Kaggle's free GPU. FaceForensics++ data lives outside OneDrive (suggested `C:\deepfake-data\ffpp`) and must never be committed; its terms forbid redistribution.
