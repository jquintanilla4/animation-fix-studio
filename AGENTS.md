# Project storage

Keep each directory under `projects/` independent so older projects can be deleted safely.

- Use the workspace launcher for `scan` and `auto`. They copy the input into the project's `assets/` folder.
- The plugin keeps four managed projects by most recent modification. For a new standalone lab in this repo, register it once after setup with `.venv/bin/python -B plugins/animation-fix/scripts/project_history.py projects/LAB_NAME`. This can move older managed folders to Trash. Never register unrelated directories.
- For labs and custom scripts, bundle any required reference clips, helper code and data in the same project. Resolve local paths from the script or project directory. Keep shared runtime dependencies in the repo's plugin, environment and model directories.
- Do not link to files in another project, import from a sibling folder or store absolute paths in project manifests or reports. If a comparison uses another project's export, copy the needed clip locally.
- Verify the project with sibling projects unavailable before handing it off. Preserve project revisions, edit history and source timestamps during migrations.
