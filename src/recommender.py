from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import pandas as pd

try:
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except Exception:  # pragma: no cover - optional dependency fallback
    CountVectorizer = None
    cosine_similarity = None

from .nlp import Preferences


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_CANDIDATES = [
    PROJECT_ROOT / "dataset" / "movie_dataset.csv",
    PROJECT_ROOT / "dataset" / "movies.csv",
]


def resolve_dataset_path() -> Path:
    for candidate in DATASET_CANDIDATES:
        if candidate.exists():
            return candidate
    return DATASET_CANDIDATES[-1]


DATASET_PATH = resolve_dataset_path()


@dataclass
class MovieRecommender:
    dataframe: pd.DataFrame

    @classmethod
    def from_csv(cls, csv_path: Path | str = DATASET_PATH) -> "MovieRecommender":
        dataframe = pd.read_csv(csv_path)
        dataframe = cls._normalize_dataframe(dataframe)

        dataframe = dataframe.copy()
        dataframe["title"] = dataframe["title"].fillna("").astype(str).str.strip()
        dataframe["genre"] = dataframe["genre"].fillna("Unknown").astype(str).str.strip()
        dataframe["keywords"] = dataframe["keywords"].fillna("").astype(str).str.strip()
        dataframe["rating"] = pd.to_numeric(dataframe["rating"], errors="coerce").fillna(0.0)
        dataframe["features"] = (
            dataframe["title"].str.lower() + " "
            + dataframe["genre"].str.lower() + " "
            + dataframe["keywords"].str.lower()
        )
        return cls(dataframe=dataframe)

    @staticmethod
    def _normalize_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
        normalized = dataframe.copy()

        if "title" not in normalized.columns and "original_title" in normalized.columns:
            normalized["title"] = normalized["original_title"]

        if "genre" not in normalized.columns:
            if "genres" in normalized.columns:
                normalized["genre"] = normalized["genres"]
            else:
                normalized["genre"] = "Unknown"

        if "rating" not in normalized.columns:
            if "vote_average" in normalized.columns:
                normalized["rating"] = normalized["vote_average"]
            else:
                normalized["rating"] = 0.0

        if "keywords" not in normalized.columns:
            keyword_sources = []
            for column_name in ["overview", "tagline", "genres", "production_companies", "cast", "director"]:
                if column_name in normalized.columns:
                    keyword_sources.append(normalized[column_name].astype(str))
            if keyword_sources:
                combined_keywords = keyword_sources[0]
                for series in keyword_sources[1:]:
                    combined_keywords = combined_keywords + " " + series
                normalized["keywords"] = combined_keywords
            else:
                normalized["keywords"] = ""

        required_columns = {"title", "genre", "rating", "keywords"}
        missing_columns = required_columns - set(normalized.columns)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"Missing required columns: {missing}")

        return normalized

    def titles(self) -> list[str]:
        return self.dataframe["title"].tolist()

    def recommend(
        self,
        preferences: Preferences,
        limit: int = 3,
    ) -> list[str]:
        candidates = self._apply_filters(preferences)
        if candidates.empty:
            candidates = self.dataframe.copy()

        if preferences.reference_movie and preferences.reference_movie in self.dataframe["title"].values:
            similar = self._recommend_similar_to_reference(preferences.reference_movie, candidates, limit)
            if similar:
                return similar

        ranked = self._rank_candidates(candidates, preferences)
        return ranked.head(limit)["title"].tolist()

    def recommend_frame(
        self,
        preferences: Preferences,
        limit: int = 3,
    ) -> pd.DataFrame:
        candidates = self._apply_filters(preferences)
        if candidates.empty:
            candidates = self.dataframe.copy()
        ranked = self._rank_candidates(candidates, preferences)
        overall_ranked = self._rank_candidates(self.dataframe, preferences)

        if preferences.reference_movie and preferences.reference_movie in self.dataframe["title"].values:
            similar = self._recommend_similar_to_reference(preferences.reference_movie, candidates, limit)
            if similar:
                reference_lower = preferences.reference_movie.lower()
                ordered = ranked[
                    ranked["title"].isin(similar) & (ranked["title"].str.lower() != reference_lower)
                ].copy()
                if len(ordered) < limit:
                    remainder = overall_ranked[
                        ~overall_ranked["title"].isin(ordered["title"])
                        & (overall_ranked["title"].str.lower() != reference_lower)
                    ]
                    ordered = pd.concat([ordered, remainder.head(limit - len(ordered))], ignore_index=True)
                return ordered.head(limit).copy()

        return ranked.head(limit).copy()

    def _apply_filters(self, preferences: Preferences) -> pd.DataFrame:
        filtered = self.dataframe.copy()

        if preferences.genres:
            genre_pattern = "|".join(re.escape(genre) for genre in preferences.genres)
            filtered = filtered[filtered["genre"].str.contains(genre_pattern, case=False, na=False, regex=True)]

        if preferences.mood:
            filtered = filtered[filtered["features"].str.contains(preferences.mood, case=False, na=False)]

        return filtered

    def _rank_candidates(self, candidates: pd.DataFrame, preferences: Preferences) -> pd.DataFrame:
        ranked = candidates.copy()
        query = self._build_query_text(preferences)
        ranked["_relevance"] = self._compute_relevance_scores(ranked, query)
        ranked = ranked.sort_values(by=["_relevance", "rating", "title"], ascending=[False, False, True])
        return ranked.drop(columns=["_relevance"], errors="ignore")

    @staticmethod
    def _build_query_text(preferences: Preferences) -> str:
        parts = [preferences.raw_text or ""]
        if preferences.genres:
            parts.append(" ".join(preferences.genres))
        if preferences.mood:
            parts.append(preferences.mood)
        return " ".join(part.strip() for part in parts if part and part.strip()).lower().strip()

    @staticmethod
    def _compute_relevance_scores(candidates: pd.DataFrame, query: str) -> pd.Series:
        if not query:
            return pd.Series(0.0, index=candidates.index)

        if CountVectorizer is not None and cosine_similarity is not None:
            vectorizer = CountVectorizer(stop_words="english")
            matrix = vectorizer.fit_transform([query] + candidates["features"].tolist())
            scores = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
            return pd.Series(scores, index=candidates.index)

        terms = [term for term in re.findall(r"\w+", query) if len(term) > 2]
        if not terms:
            return pd.Series(0.0, index=candidates.index)

        score = pd.Series(0.0, index=candidates.index)
        feature_text = candidates["features"].fillna("")
        for term in terms:
            score += feature_text.str.contains(term, case=False, na=False, regex=False).astype(float)
        return score

    def _recommend_similar_to_reference(
        self,
        reference_movie: str,
        candidate_frame: pd.DataFrame,
        limit: int,
    ) -> list[str]:
        if len(candidate_frame) <= 1:
            return []

        if CountVectorizer is None or cosine_similarity is None:
            return self._fallback_similarity(reference_movie, candidate_frame, limit)

        indexed = candidate_frame.reset_index(drop=True)
        reference_rows = indexed[indexed["title"].str.lower() == reference_movie.lower()]
        if reference_rows.empty:
            return []

        vectorizer = CountVectorizer()
        matrix = vectorizer.fit_transform(indexed["features"])
        similarities = cosine_similarity(matrix)
        reference_index = reference_rows.index[0]
        similarity_scores = list(enumerate(similarities[reference_index]))
        similarity_scores = [item for item in similarity_scores if item[0] != reference_index]
        similarity_scores.sort(key=lambda item: (item[1], indexed.loc[item[0], "rating"]), reverse=True)
        return indexed.iloc[[index for index, _ in similarity_scores[:limit]]]["title"].tolist()

    def _fallback_similarity(
        self,
        reference_movie: str,
        candidate_frame: pd.DataFrame,
        limit: int,
    ) -> list[str]:
        indexed = candidate_frame.reset_index(drop=True)
        reference_rows = indexed[indexed["title"].str.lower() == reference_movie.lower()]
        if reference_rows.empty:
            return []

        reference_row = reference_rows.iloc[0]
        reference_terms = set((reference_row["genre"] + " " + reference_row["keywords"]).lower().split())

        scores: list[tuple[int, int, float]] = []
        for index, row in indexed.iterrows():
            if row["title"].lower() == reference_movie.lower():
                continue
            row_terms = set((row["genre"] + " " + row["keywords"]).lower().split())
            overlap = len(reference_terms & row_terms)
            scores.append((index, overlap, float(row["rating"])))

        scores.sort(key=lambda item: (item[1], item[2]), reverse=True)
        return indexed.iloc[[index for index, _, _ in scores[:limit]]]["title"].tolist()


def recommend_movies(
    preferences: Preferences,
    limit: int = 3,
    csv_path: Path | str = DATASET_PATH,
) -> list[str]:
    recommender = MovieRecommender.from_csv(csv_path)
    if preferences.surprise_me:
        ranked = recommender.dataframe.sort_values(by=["rating", "title"], ascending=[False, True])
        return ranked.head(limit)["title"].tolist()
    return recommender.recommend(preferences, limit=limit)


def recommend_movies_frame(
    preferences: Preferences,
    limit: int = 3,
    csv_path: Path | str = DATASET_PATH,
) -> pd.DataFrame:
    recommender = MovieRecommender.from_csv(csv_path)
    if preferences.surprise_me:
        ranked = recommender.dataframe.sort_values(by=["rating", "title"], ascending=[False, True])
        return ranked.head(limit).copy()
    return recommender.recommend_frame(preferences, limit=limit)