# Agent instructions

## Git workflow

`master` is protected: changes reach it only through a pull request.

- Never commit on `master` or push to it, including force pushes.
- Before editing, create a branch from up-to-date `master`: `git fetch origin && git switch -c <short-topic-name> origin/master`.
- Push the branch with `git push -u origin <branch>`, then stop. The repo owner creates and merges the pull request; do not open one.
- Do not credit Claude or any AI tool: no `Co-Authored-By` trailer in commits and no "Generated with" line anywhere.
