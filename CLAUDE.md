# Agent instructions

## Git workflow

`master` is protected: changes reach it only through a pull request.

- Never commit on `master` or push to it, including force pushes.
- Before editing, create a branch from up-to-date `master`: `git fetch origin && git switch -c <short-topic-name> origin/master`.
- Push the branch with `git push -u origin <branch>` and open a pull request against `master`.
- Leave merging to the repo owner unless they ask for it.
