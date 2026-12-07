---
name: myl7-scoped-commit-msg
description: Write or review a Git commit message with an optional scope.
---

# Write a commit message

Read the changes the commit will contain.
When the changes are staged, use `git diff --cached` to see what will ship in the commit.

## Write the subject

Summarize the change in a short sentence-case subject, such as `Add license`.
Omit the final period on a single-sentence subject.

A scope is optional.
If you use one, choose an allowed singular name that describes the change.
Write it before the subject as in `dep: Update pytest to 8.3.5`.
Keep the subject in sentence case after the prefix.

- The predefined scopes are `ci`, `dep`, `doc`, `bench`, `build`, and `example`.
- Use an additional scope only when the user explicitly defines it in a prompt or instruction file. A prefix in the Git history alone does not qualify.
- Always exclude `feat`, `fix`, and `change` as scopes. If no allowed scope fits, omit the prefix.

## Add context when needed

If the diff explains the change, omit the body.
If a contributor needs context the diff cannot show, leave a blank line and explain that context in the body.
If you choose to include a trailer, put it in a separate final paragraph.
