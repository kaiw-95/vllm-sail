# SPDX-License-Identifier: Apache-2.0
"""Review checks used by the default-branch CI command controller."""


def approved_head(github, repository, pull_request, *, require_head_review=True):
    owner, name = repository.split("/")
    sha = pull_request["head"]["sha"]
    query = """
        query($owner: String!, $name: String!, $number: Int!, $after: String,
              $requireHeadReview: Boolean!) {
          repository(owner: $owner, name: $name) {
            pullRequest(number: $number) {
              state headRefOid reviewDecision
              latestOpinionatedReviews(first: 100, after: $after, writersOnly: true)
                @include(if: $requireHeadReview) {
                nodes { state commit { oid } }
                pageInfo { hasNextPage endCursor }
              }
            }
          }
        }
        """
    variables = dict(
        owner=owner,
        name=name,
        number=pull_request["number"],
        requireHeadReview=require_head_review,
    )
    after = None
    while True:
        result = github.graphql(query, {**variables, "after": after})
        pr = (result.get("repository") or {}).get("pullRequest") or {}
        if (
            pr.get("state") != "OPEN"
            or pr.get("headRefOid") != sha
            or pr.get("reviewDecision") != "APPROVED"
        ):
            return False
        if not require_head_review:
            return True
        reviews = pr["latestOpinionatedReviews"]
        if any(
            review["state"] == "APPROVED"
            and (review.get("commit") or {}).get("oid") == sha
            for review in reviews["nodes"]
        ):
            return True
        page = reviews["pageInfo"]
        if (
            not page["hasNextPage"]
            or not page["endCursor"]
            or page["endCursor"] == after
        ):
            return False
        after = page["endCursor"]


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
