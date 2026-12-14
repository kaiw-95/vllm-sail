# Generated public references

Change the Recipe YAML, policies, and accuracy goldens using the
[Recipe authoring guide](../../tests/ppu/AUTHORING.md). Change runtime variable
declarations, including public defaults, choices, aliases, and descriptions, in
[`vllm_sail/envs.py`](../../vllm_sail/envs.py). Put usage guidance in
[Configuration](../user_guide/configuration.md).

Use the [Recipe matrix entry](../../tests/ppu/README.md) and the
[runtime variable entry](../user_guide/environment_variables.md) for local
render commands. Keep generated files out of commits. PRs affecting these
references show changes in the **Recipe CI Validate** Actions Summary, along
with the Recipe Resolved Command Diff when applicable. Download `public-docs`
from the run for the full Markdown. The environment reference describes
declarations and defaults. The Recipe matrix shows public configuration
declared in source. Keep credentials, internal infrastructure, and actual
process environment values out of both inputs.

## First publication

1. An upstream maintainer opens the repository Wiki and creates its initial
   `Home` page. GitHub requires an initial page before the Wiki Git repository
   can be cloned. Keep editing restricted to repository collaborators.
   [GitHub Wiki setup](https://docs.github.com/en/communities/documenting-your-project-with-wikis/adding-or-editing-wiki-pages)
2. Configure the upstream Actions environment `public-wiki` to allow deployments
   from `main` only. Add an environment secret `WIKI_TOKEN` with Git write access
   to the upstream Wiki. Use a dedicated identity with write access limited to
   this repository. Prefer an expiring repository-scoped token with Contents
   read/write if the Wiki accepts it. Where Wiki authentication requires a
   classic PAT, use only `public_repo` from the dedicated identity. Follow any
   organization authorization requirements.
3. After the workflow lands, dispatch **Publish public Wiki references** from
   `main`. Verify both page links from the repository entry docs and the source
   commit links on each page.

## Publication and recovery

The publisher serializes runs, renders both pages from current upstream `main`,
and links each page and its repository references to that commit. When the
generated content matches both published pages, it skips the Wiki commit. A newer main
push supersedes an in-progress render when its source SHA is no longer current.
The Wiki credential is available only to the publishing step in the upstream
environment. The publisher stages only `PPU-Recipe-CI-Matrix.md` and
`Runtime-Environment-Variables.md`. It rejects existing pages at those paths
without the generated ownership marker.

For a failed clone, verify that the Wiki is enabled and its initial page exists.
For a rejected push, check the Wiki token, environment configuration, and Wiki
edit permissions. A concurrent Wiki edit can reject the fast-forward push.
Resolve ownership conflicts with the Wiki maintainer, then dispatch the workflow
on `main` to regenerate from a fresh source and Wiki checkout. Apply content
corrections through a source PR and republish. Edit the Wiki's hand-authored
pages independently.

## In-flight PRs

Update your branch from upstream `main` after this migration lands. If a
snapshot conflicts, keep the upstream entry docs at
`tests/ppu/README.md` and `docs/user_guide/environment_variables.md`. Retain
your authored changes in the recipes, policy, goldens, variable declarations,
and guides. Re-render locally, review the new PR summary and artifact, and
update the Recipe sign-off with the applicable validation links.
