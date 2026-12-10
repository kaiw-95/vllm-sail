# SPDX-License-Identifier: Apache-2.0
"""Review checks used by the default-branch CI command controller."""


def approved_head(github, repository, number, sha):
    owner, name = repository.split("/")
    result = github.graphql(
        """
        query($owner: String!, $name: String!, $number: Int!) {
          repository(owner: $owner, name: $name) {
            pullRequest(number: $number) { state headRefOid reviewDecision }
          }
        }
        """,
        {"owner": owner, "name": name, "number": number},
    )
    pr = (result.get("repository") or {}).get("pullRequest") or {}
    return (
        pr.get("state") == "OPEN"
        and pr.get("headRefOid") == sha
        and pr.get("reviewDecision") == "APPROVED"
    )


def has_trusted_approval(reviews, trusted, can_write):
    latest = {}
    for review in sorted(reviews, key=lambda r: (r.get("submitted_at") or "", r["id"])):
        if review.get("user") and review["state"] in {
            "APPROVED",
            "CHANGES_REQUESTED",
            "DISMISSED",
        }:
            latest[review["user"]["login"].lower()] = review["state"]
    return any(
        state == "APPROVED" and (login in trusted or can_write(login))
        for login, state in latest.items()
    )
