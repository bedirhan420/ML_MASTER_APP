"""İki değişken arasındaki ilişki için uygun testi otomatik seçer.

Akış:
* sayısal - sayısal      -> normallik -> Pearson / Spearman
* kategorik - kategorik  -> Ki-kare (Cramér's V)
* sayısal - kategorik    -> 2 grup: t / Welch / Mann-Whitney, 3+ grup: ANOVA / Alexander-Govern / Kruskal
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from ..core.exceptions import ValidationError
from ..utils.columns import is_categorical

SHAPIRO_LIMIT = 5000


@dataclass
class HypothesisResult:
    test_name: str
    statistic: float
    p_value: float
    alpha: float
    notes: List[str] = field(default_factory=list)
    effect_size: Optional[str] = None
    kind: str = ""  # "num-num", "cat-cat", "num-cat"

    @property
    def significant(self) -> bool:
        return self.p_value < self.alpha

    def summary(self) -> str:
        lines = list(self.notes)
        lines.append("")
        lines.append(f"Test: {self.test_name}")
        lines.append(f"İstatistik: {self.statistic:.4f}")
        lines.append(f"p-değeri: {self.p_value:.4g}")
        if self.effect_size:
            lines.append(f"Etki büyüklüğü: {self.effect_size}")
        verdict = ("Anlamlı fark/ilişki var (H0 reddedildi)." if self.significant
                   else "Anlamlı fark/ilişki bulunamadı (H0 reddedilemedi).")
        lines.append(f"Sonuç (α = {self.alpha}): {verdict}")
        return "\n".join(lines)


def is_normal(values: pd.Series, alpha: float) -> tuple[bool, str]:
    values = values.dropna()
    if len(values) < 3:
        raise ValidationError("Normallik testi için en az 3 gözlem gerekli.")
    if values.nunique() == 1:
        return False, "sabit"
    if len(values) <= SHAPIRO_LIMIT:
        return stats.shapiro(values)[1] > alpha, "Shapiro-Wilk"
    # Büyük örneklemde D'Agostino K² (Shapiro 5000 üzerinde güvenilir değil)
    return stats.normaltest(values)[1] > alpha, "D'Agostino K²"


class HypothesisTester:
    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha

    def run(self, df: pd.DataFrame, col1: str, col2: str) -> HypothesisResult:
        if col1 == col2:
            raise ValidationError("İki farklı sütun seçin.")
        data = df[[col1, col2]].dropna()
        if len(data) < 3:
            raise ValidationError("Eksik değerler çıkarıldıktan sonra yeterli satır kalmadı.")
        cat1, cat2 = is_categorical(data[col1]), is_categorical(data[col2])
        notes = [
            f"{col1}: {'kategorik' if cat1 else 'sayısal'}",
            f"{col2}: {'kategorik' if cat2 else 'sayısal'}",
            f"Kullanılan satır: {len(data)}",
        ]
        if not cat1 and not cat2:
            return self._numeric_numeric(data[col1], data[col2], notes)
        if cat1 and cat2:
            return self._categorical_categorical(data[col1], data[col2], notes)
        numeric, category = (col2, col1) if cat1 else (col1, col2)
        return self._numeric_categorical(data[numeric], data[category], notes)

    # --- sayısal x sayısal ---------------------------------------------------
    def _numeric_numeric(self, x: pd.Series, y: pd.Series, notes: List[str]) -> HypothesisResult:
        nx, tx = is_normal(x, self.alpha)
        ny, _ = is_normal(y, self.alpha)
        notes.append(f"Normallik ({tx}): {x.name} {'normal' if nx else 'normal değil'}, "
                     f"{y.name} {'normal' if ny else 'normal değil'}")
        if nx and ny:
            r, p = stats.pearsonr(x, y)
            name = "Pearson korelasyonu"
        else:
            r, p = stats.spearmanr(x, y)
            name = "Spearman korelasyonu"
        return HypothesisResult(name, float(r), float(p), self.alpha, notes,
                                f"r = {r:.3f} ({_strength(abs(r))})", "num-num")

    # --- kategorik x kategorik -----------------------------------------------
    def _categorical_categorical(self, a: pd.Series, b: pd.Series, notes: List[str]) -> HypothesisResult:
        table = pd.crosstab(a, b)
        if min(table.shape) < 2:
            raise ValidationError("Her iki sütunda da en az 2 kategori olmalı.")
        chi2, p, _, expected = stats.chi2_contingency(table)
        if (expected < 5).mean() > 0.2:
            notes.append("Uyarı: beklenen frekansı 5'ten küçük hücre oranı %20'nin üstünde; sonuç güvenilir olmayabilir.")
        n = table.values.sum()
        v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
        return HypothesisResult("Ki-kare bağımsızlık testi", float(chi2), float(p), self.alpha, notes,
                                f"Cramér's V = {v:.3f} ({_strength(v)})", "cat-cat")

    # --- sayısal x kategorik -------------------------------------------------
    def _numeric_categorical(self, values: pd.Series, groups: pd.Series, notes: List[str]) -> HypothesisResult:
        samples = [values[groups == g] for g in groups.unique()]
        samples = [s for s in samples if len(s) >= 3]
        if len(samples) < 2:
            raise ValidationError("En az 3 gözlemi olan en az 2 grup gerekli.")
        if len(samples) > 50:
            raise ValidationError("Kategorik sütunda çok fazla grup var (>50).")
        normal = all(is_normal(s, self.alpha)[0] for s in samples)
        equal_var = stats.levene(*samples)[1] > self.alpha
        notes.append(f"Grup sayısı: {len(samples)}")
        notes.append(f"Tüm gruplar normal: {'evet' if normal else 'hayır'}; varyanslar eşit: {'evet' if equal_var else 'hayır'}")

        if len(samples) == 2:
            a, b = samples
            if normal:
                stat, p = stats.ttest_ind(a, b, equal_var=equal_var)
                name = "Bağımsız t-testi" if equal_var else "Welch t-testi"
            else:
                stat, p = stats.mannwhitneyu(a, b, alternative="two-sided")
                name = "Mann-Whitney U"
            pooled = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
            d = (a.mean() - b.mean()) / pooled if pooled else 0.0
            return HypothesisResult(name, float(stat), float(p), self.alpha, notes,
                                    f"Cohen's d = {d:.3f}", "num-cat")

        if normal and equal_var:
            stat, p = stats.f_oneway(*samples)
            name = "Tek yönlü ANOVA"
        elif normal:
            res = stats.alexandergovern(*samples)
            stat, p = res.statistic, res.pvalue
            name = "Alexander-Govern (eşit olmayan varyanslı ANOVA)"
        else:
            stat, p = stats.kruskal(*samples)
            name = "Kruskal-Wallis"
        all_values = pd.concat(samples)
        ss_between = sum(len(s) * (s.mean() - all_values.mean()) ** 2 for s in samples)
        ss_total = ((all_values - all_values.mean()) ** 2).sum()
        eta = ss_between / ss_total if ss_total else 0.0
        return HypothesisResult(name, float(stat), float(p), self.alpha, notes, f"η² = {eta:.3f}", "num-cat")


def _strength(value: float) -> str:
    if value < 0.1:
        return "önemsiz"
    if value < 0.3:
        return "zayıf"
    if value < 0.5:
        return "orta"
    return "güçlü"
