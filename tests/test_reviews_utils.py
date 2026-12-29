import pandas as pd

from utils.reviews_utils import unify_descriptions


def test_unify_descriptions_collapses_user_review_counts():
    df = pd.DataFrame(
        {
            "review_score_desc": [
                "No user reviews",
                "3 user reviews",
                "12 user reviews",
                "Mixed",
            ]
        }
    )

    result = unify_descriptions(df)

    assert result["review_score_desc"].tolist() == [
        "Few user reviews",
        "Few user reviews",
        "Few user reviews",
        "Mixed",
    ]
