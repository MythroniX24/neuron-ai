# Rules for agents

These rules apply to every change in this repository.

## 1. Branch: `master` only

- Put every commit on `master`. Nothing else.
- Do not commit to `freebuff/*` or to any other branch.
- Do not create new branches.
- Push only to `master`: `git push origin master`.
- Kaggle always clones `master`. If a change is not on `master`, the training run does not see it.
- If another branch holds a change, move that change to `master` first.

## 2. Commits

- Make one clear commit for each fix or optimization.
- Write the commit message in simple English. Say what changed and why.
- Do not commit build output, checkpoints, model weights or caches.

## 3. Secrets

- Never put a key, token or password in a file, a commit or a message.
- Keep secrets in the Kaggle or Freebuff project secrets.

## 4. Speed work

- Change speed only in ways that keep the math the same. Do not change model quality.
- Check the change with a compile or a focused test before you push.

## 5. Kaggle training runs

- Never start, push or restart a Kaggle training run without asking the user first.
- Wait for a clear "yes" from the user before every run.
- Checking status, logs and outputs is allowed without asking.

## 6. Kaggle API

- The `KAGGLE_API_TOKEN` secret is available in the environment for the `kaggle` CLI.
- Use it to push a kernel version, set the accelerator, and check run status.
- Never print, log, or commit the token.
