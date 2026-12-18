"""Construction baseline/current pour les expériences de drift (Eurybia).

Le notebook ``2025_Drift_model_and_retraining.ipynb`` construisait ses
jeux de comparaison à la main, avec deux erreurs qui invalidaient
l'expérience de drift franc (``nb_rooms + 1``) :

1. le décalage était appliqué à ``df_total`` *avant* le split, donc
   baseline et current étaient décalés de la même façon et aucun drift
   n'était en réalité introduit entre les deux ;
2. le label (``price``) restait dans les deux jeux alors que la
   consigne du notebook demande de l'exclure : le classifieur de drift
   pouvait alors s'appuyer sur la cible au lieu des seules features.

Ce module factorise la construction correcte (celle déjà utilisée,
à la main, pour le drift subtil du notebook) : split disjoint et
reproductible, label exclu, décalage/échelle appliqués au seul jeu
current, DataFrame d'origine jamais modifié.

Exemple (remplace les cellules Eurybia du notebook) :

    df_total = pd.read_csv("houses_2024.csv")
    # Sans drift : les deux jeux viennent de la même distribution.
    df_baseline, df_current = make_baseline_current(df_total, label="price")
    # Drift franc : +1 pièce uniquement côté production.
    df_baseline, df_current = make_baseline_current(
        df_total, label="price", shift={"nb_rooms": 1}
    )
    # Drift subtil : taille +5 % uniquement côté production.
    df_baseline, df_current = make_baseline_current(
        df_total, label="price", scale={"size": 1.05}
    )
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd
from pandas.api.types import is_numeric_dtype

__all__ = ["make_baseline_current"]


def make_baseline_current(
    df: pd.DataFrame,
    *,
    label: str | None = None,
    frac_current: float = 0.5,
    random_state: int = 42,
    shift: Mapping[str, float] | None = None,
    scale: Mapping[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``df`` en (baseline, current) disjoints, drift côté current.

    Parameters
    ----------
    df:
        Jeu complet. Il n'est jamais modifié.
    label:
        Colonne cible à exclure des deux jeux (ex. ``"price"``), ou
        ``None`` si ``df`` ne contient que des features.
    frac_current:
        Fraction des lignes affectées au jeu current, dans ``(0, 1)``.
    random_state:
        Graine du tirage, pour un split reproductible.
    shift:
        Décalages additifs par colonne, appliqués au seul jeu current
        (ex. ``{"nb_rooms": 1}``).
    scale:
        Facteurs multiplicatifs par colonne, appliqués au seul jeu
        current (ex. ``{"size": 1.05}``).

    Returns
    -------
    (df_baseline, df_current)
        Deux DataFrames disjoints dont l'union des index couvre ``df``,
        sans la colonne label. Le baseline contient les valeurs
        d'origine ; seul le current porte le drift demandé.
    """
    if not 0.0 < frac_current < 1.0:
        raise ValueError(f"frac_current doit être dans (0, 1), reçu {frac_current}")
    if len(df) < 2:
        raise ValueError("df doit contenir au moins 2 lignes pour un split")

    shift = dict(shift or {})
    scale = dict(scale or {})

    if label is not None and label not in df.columns:
        raise ValueError(f"label {label!r} absent des colonnes de df")
    for kind, changes in (("shift", shift), ("scale", scale)):
        for column in changes:
            if column == label:
                raise ValueError(
                    f"{kind} sur le label {column!r} : le label est exclu "
                    "des jeux de drift, décaler une feature"
                )
            if column not in df.columns:
                raise ValueError(f"{kind} sur colonne inconnue {column!r}")
            if not is_numeric_dtype(df[column]):
                raise ValueError(f"{kind} sur colonne non numérique {column!r}")

    features = df.drop(columns=[label]) if label is not None else df
    current = features.sample(frac=frac_current, random_state=random_state).copy()
    baseline = features.drop(index=current.index).copy()
    if current.empty or baseline.empty:
        raise ValueError(
            f"split vide (baseline={len(baseline)}, current={len(current)}) : "
            "ajuster frac_current ou la taille de df"
        )

    for column, delta in shift.items():
        current[column] = current[column] + delta
    for column, factor in scale.items():
        current[column] = current[column] * factor

    return baseline, current
