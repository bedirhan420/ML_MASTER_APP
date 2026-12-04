"""Somut özellik mühendisliği operasyonları.

Yeni operasyon eklemek için ``FeatureOperation``'dan türetip ``registry.py``
içindeki listeye eklemek yeterli; arayüz formu parametrelerden otomatik oluşur.
"""
from __future__ import annotations

import operator
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..core.exceptions import ValidationError
from ..utils.params import ColumnFilter, Kind, Param, parse_scalar
from .base import FeatureOperation, require_numeric, safe_token

COMPARE_OPS = {
    ">": (operator.gt, "gt"), "<": (operator.lt, "lt"), ">=": (operator.ge, "ge"),
    "<=": (operator.le, "le"), "==": (operator.eq, "eq"), "!=": (operator.ne, "ne"),
}
NUM = ColumnFilter.NUMERIC
CAT = ColumnFilter.CATEGORICAL


def _col(name="column", label="Sütun", flt=ColumnFilter.ANY, **kw) -> Param:
    return Param(name, label, Kind.COLUMN, column_filter=flt, **kw)


def _join(*parts: Any) -> str:
    return "_".join(safe_token(p) for p in parts if p not in (None, ""))


# =============================================================================
# Matematik
# =============================================================================
class ArithmeticOperation(FeatureOperation):
    name = "Dört işlem"
    category = "Matematik"
    description = "İki sütun ya da bir sütun ile sabit sayı arasında işlem yapar."
    OPS = {"+": (operator.add, "plus"), "-": (operator.sub, "minus"),
           "*": (operator.mul, "times"), "/": (operator.truediv, "div")}

    def params(self, df):
        return [
            _col("left", "Sütun 1", NUM),
            Param("op", "İşlem", Kind.CHOICE, "+", choices=list(self.OPS)),
            Param("right_type", "İkinci terim", Kind.CHOICE, "column",
                  choices=[("column", "Sütun"), ("constant", "Sabit sayı")]),
            _col("right", "Sütun 2", NUM, visible_when={"right_type": ("column",)}),
            Param("constant", "Sabit", Kind.FLOAT, 1.0, visible_when={"right_type": ("constant",)}),
        ]

    def suggest_name(self, v):
        right = v.get("right") if v.get("right_type") == "column" else v.get("constant")
        op = self.OPS.get(v.get("op"), (None, "op"))[1]
        return _join(v.get("left"), op, right) if v.get("left") else ""

    def compute(self, df, v, output):
        require_numeric(df, v["left"])
        right = df[v["right"]] if v["right_type"] == "column" else v["constant"]
        if v["right_type"] == "column":
            require_numeric(df, v["right"])
        func = self.OPS[v["op"]][0]
        result = func(df[v["left"]], right)
        df[output] = result.replace([np.inf, -np.inf], np.nan) if v["op"] == "/" else result
        return df


class LogOperation(FeatureOperation):
    name = "Logaritma"
    category = "Matematik"
    description = "Sağa çarpık dağılımları sıkıştırır. log1p sıfır içeren veride güvenlidir."
    FUNCS = {"log": np.log, "log1p": np.log1p, "log10": np.log10, "log2": np.log2}

    def params(self, df):
        return [_col(flt=NUM), Param("func", "Fonksiyon", Kind.CHOICE, "log1p", choices=list(self.FUNCS))]

    def suggest_name(self, v):
        return _join(v.get("func"), v.get("column")) if v.get("column") else ""

    def compute(self, df, v, output):
        col, func = v["column"], v["func"]
        require_numeric(df, col)
        minimum = df[col].min()
        if func == "log1p" and minimum <= -1:
            raise ValidationError("log1p için tüm değerler -1'den büyük olmalı.")
        if func != "log1p" and minimum <= 0:
            raise ValidationError(f"{func} için tüm değerler 0'dan büyük olmalı. log1p deneyin.")
        df[output] = self.FUNCS[func](df[col])
        return df


class PowerTransformOperation(FeatureOperation):
    name = "Kuvvet dönüşümü"
    category = "Matematik"
    description = "Karekök, kare, ters alma veya Box-Cox / Yeo-Johnson ile dağılımı normale yaklaştırır."
    METHODS = [("sqrt", "Karekök"), ("square", "Kare"), ("cube", "Küp"), ("reciprocal", "1 / x"),
               ("boxcox", "Box-Cox (x > 0)"), ("yeojohnson", "Yeo-Johnson")]

    def params(self, df):
        return [_col(flt=NUM), Param("method", "Yöntem", Kind.CHOICE, "yeojohnson", choices=self.METHODS)]

    def suggest_name(self, v):
        return _join(v.get("column"), v.get("method")) if v.get("column") else ""

    def compute(self, df, v, output):
        col, method = v["column"], v["method"]
        require_numeric(df, col)
        s = df[col].astype(float)
        if method == "sqrt":
            if (s < 0).any():
                raise ValidationError("Karekök için negatif değer olmamalı.")
            df[output] = np.sqrt(s)
        elif method == "square":
            df[output] = s ** 2
        elif method == "cube":
            df[output] = s ** 3
        elif method == "reciprocal":
            df[output] = (1 / s).replace([np.inf, -np.inf], np.nan)
        else:
            valid = s.dropna()
            if method == "boxcox" and (valid <= 0).any():
                raise ValidationError("Box-Cox için tüm değerler 0'dan büyük olmalı.")
            from scipy import stats  # ağır modül; sadece burada gerekli
            func = stats.boxcox if method == "boxcox" else stats.yeojohnson
            transformed, _ = func(valid.values)
            df[output] = pd.Series(transformed, index=valid.index).reindex(df.index)
        return df


class InteractionOperation(FeatureOperation):
    name = "Etkileşim terimi"
    category = "Matematik"
    description = "Seçilen sayısal sütunları çarparak etkileşim özelliği üretir."

    def params(self, df):
        return [Param("columns", "Sütunlar (2+)", Kind.COLUMNS, column_filter=NUM)]

    def suggest_name(self, v):
        cols = v.get("columns") or []
        return "_x_".join(safe_token(c) for c in cols) if len(cols) >= 2 else ""

    def compute(self, df, v, output):
        cols = v["columns"]
        if len(cols) < 2:
            raise ValidationError("En az iki sütun seçin.")
        require_numeric(df, *cols)
        df[output] = df[cols].prod(axis=1, min_count=len(cols))
        return df


class ModuloOperation(FeatureOperation):
    name = "Mod alma"
    category = "Matematik"
    description = "Bölümden kalanı ya da tam bölünebilirliği (1/0) hesaplar."

    def params(self, df):
        return [
            _col(flt=NUM),
            Param("divisor", "Bölen", Kind.INT, 2, min=1),
            Param("output_type", "Sonuç", Kind.CHOICE, "flag",
                  choices=[("flag", "Tam bölünür mü (1/0)"), ("remainder", "Kalan")]),
        ]

    def suggest_name(self, v):
        return _join(v.get("column"), "mod", v.get("divisor")) if v.get("column") else ""

    def compute(self, df, v, output):
        require_numeric(df, v["column"])
        remainder = df[v["column"]] % v["divisor"]
        df[output] = (remainder == 0).astype(int) if v["output_type"] == "flag" else remainder
        return df


# =============================================================================
# Karşılaştırma ve koşul
# =============================================================================
class CompareValueOperation(FeatureOperation):
    name = "Sayı ile karşılaştır"
    category = "Karşılaştırma ve koşul"
    description = "Koşul sağlanıyorsa birinci, sağlanmıyorsa ikinci etiketi yazar."

    def params(self, df):
        return [
            _col(flt=NUM),
            Param("op", "Koşul", Kind.CHOICE, ">", choices=list(COMPARE_OPS)),
            Param("value", "Değer", Kind.FLOAT, 0.0),
            Param("true_label", "Doğruysa", Kind.TEXT, "1"),
            Param("false_label", "Yanlışsa", Kind.TEXT, "0"),
        ]

    def suggest_name(self, v):
        if not v.get("column") or v.get("op") not in COMPARE_OPS:
            return ""
        return _join(v["column"], COMPARE_OPS[v["op"]][1], v.get("value"))

    def compute(self, df, v, output):
        require_numeric(df, v["column"])
        cond = COMPARE_OPS[v["op"]][0](df[v["column"]], v["value"])
        df[output] = _labels(cond, v["true_label"], v["false_label"])
        return df


def _labels(condition: pd.Series, true_label: str, false_label: str) -> pd.Series:
    t, f = parse_scalar(true_label), parse_scalar(false_label)
    return pd.Series(np.where(condition, t, f), index=condition.index)


class CompareColumnsOperation(FeatureOperation):
    name = "Sütunları karşılaştır"
    category = "Karşılaştırma ve koşul"
    description = "İki sütunu satır satır karşılaştırır."

    def params(self, df):
        return [
            _col("left", "Sütun 1"),
            Param("op", "Koşul", Kind.CHOICE, ">", choices=list(COMPARE_OPS)),
            _col("right", "Sütun 2"),
            Param("true_label", "Doğruysa", Kind.TEXT, "1"),
            Param("false_label", "Yanlışsa", Kind.TEXT, "0"),
        ]

    def suggest_name(self, v):
        if not (v.get("left") and v.get("right")) or v.get("op") not in COMPARE_OPS:
            return ""
        return _join(v["left"], COMPARE_OPS[v["op"]][1], v["right"])

    def compute(self, df, v, output):
        try:
            cond = COMPARE_OPS[v["op"]][0](df[v["left"]], df[v["right"]])
        except TypeError as exc:
            raise ValidationError("Bu iki sütun karşılaştırılamıyor (tipleri uyumsuz).") from exc
        df[output] = _labels(cond, v["true_label"], v["false_label"])
        return df


class DropRowsByConditionOperation(FeatureOperation):
    name = "Koşula göre satır sil"
    category = "Karşılaştırma ve koşul"
    description = "Koşulu sağlayan satırları veriden çıkarır. Geri al ile dönülebilir."
    needs_output_name = False

    def params(self, df):
        return [
            _col(flt=NUM),
            Param("op", "Koşul", Kind.CHOICE, ">", choices=list(COMPARE_OPS)),
            Param("value", "Değer", Kind.FLOAT, 0.0),
        ]

    def compute(self, df, v, output):
        require_numeric(df, v["column"])
        cond = COMPARE_OPS[v["op"]][0](df[v["column"]], v["value"])
        if not cond.any():
            raise ValidationError("Koşulu sağlayan satır yok.")
        return df.loc[~cond].reset_index(drop=True)


# =============================================================================
# Ölçekleme ve dönüşüm
# =============================================================================
class ScaleOperation(FeatureOperation):
    name = "Ölçekle"
    category = "Ölçekleme ve dönüşüm"
    description = "Tek bir sütunu z-skor, min-max ya da robust ölçekleme ile dönüştürür."
    METHODS = [("zscore", "Z-skor"), ("minmax", "Min-Max (0-1)"), ("robust", "Robust (medyan / IQR)")]

    def params(self, df):
        return [_col(flt=NUM), Param("method", "Yöntem", Kind.CHOICE, "zscore", choices=self.METHODS)]

    def suggest_name(self, v):
        return _join(v.get("column"), v.get("method")) if v.get("column") else ""

    def compute(self, df, v, output):
        s = df[v["column"]].astype(float)
        if v["method"] == "zscore":
            denom, center = s.std(), s.mean()
        elif v["method"] == "minmax":
            denom, center = s.max() - s.min(), s.min()
        else:
            denom, center = s.quantile(0.75) - s.quantile(0.25), s.median()
        if not denom:
            raise ValidationError("Sütunun değişkenliği yok; ölçeklenemez.")
        df[output] = (s - center) / denom
        return df


class ClipOperation(FeatureOperation):
    name = "Uç değerleri kırp"
    category = "Ölçekleme ve dönüşüm"
    description = "Değerleri seçilen yüzdelik dilimlere sıkıştırır (winsorize). Satır silinmez."

    def params(self, df):
        return [
            _col(flt=NUM),
            Param("lower", "Alt yüzdelik", Kind.FLOAT, 1.0, min=0, max=50),
            Param("upper", "Üst yüzdelik", Kind.FLOAT, 99.0, min=50, max=100),
        ]

    def suggest_name(self, v):
        return _join(v.get("column"), "clipped") if v.get("column") else ""

    def compute(self, df, v, output):
        s = df[v["column"]]
        df[output] = s.clip(s.quantile(v["lower"] / 100), s.quantile(v["upper"] / 100))
        return df


# =============================================================================
# Kategorik / encoding
# =============================================================================
class CategoryMappingOperation(FeatureOperation):
    name = "Kategori -> sayı (elle eşleme)"
    category = "Kategorik / encoding"
    description = "Her kategoriye istediğiniz sayıyı atayın. Sıralı kategoriler için uygundur."

    def params(self, df):
        return [
            _col(flt=CAT),
            Param("mapping", "Eşleme", Kind.MAPPING, depends_on="column",
                  help="Boş bırakılan kategoriler NaN olur."),
        ]

    def suggest_name(self, v):
        return _join(v.get("column"), "encoded") if v.get("column") else ""

    def compute(self, df, v, output):
        mapping = {}
        for key, text in (v.get("mapping") or {}).items():
            if str(text).strip() == "":
                continue
            try:
                mapping[key] = float(str(text).replace(",", "."))
            except ValueError as exc:
                raise ValidationError(f"'{key}' için sayı girin.") from exc
        if not mapping:
            raise ValidationError("En az bir kategori için değer girin.")
        df[output] = df[v["column"]].map(mapping)
        return df


class OrdinalEncodingOperation(FeatureOperation):
    name = "Label encoding"
    category = "Kategorik / encoding"
    description = "Kategorileri 0, 1, 2… ile numaralar. Sıra: alfabetik ya da frekansa göre."

    def params(self, df):
        return [_col(flt=CAT), Param("order", "Sıralama", Kind.CHOICE, "alpha",
                                     choices=[("alpha", "Alfabetik"), ("freq", "Sıklığa göre")])]

    def suggest_name(self, v):
        return _join(v.get("column"), "label") if v.get("column") else ""

    def compute(self, df, v, output):
        s = df[v["column"]]
        cats = s.value_counts().index.tolist() if v["order"] == "freq" else sorted(s.dropna().unique(), key=str)
        df[output] = s.map({c: i for i, c in enumerate(cats)})
        return df


class OneHotOperation(FeatureOperation):
    name = "One-hot encoding"
    category = "Kategorik / encoding"
    description = "Her kategori için 0/1 sütunu oluşturur. Ad alanı ön ek olarak kullanılır."

    def params(self, df):
        return [_col(flt=CAT),
                Param("drop_first", "İlk kategoriyi at (çoklu doğrusallığı önler)", Kind.BOOL, False),
                Param("drop_original", "Orijinal sütunu sil", Kind.BOOL, False)]

    def suggest_name(self, v):
        return safe_token(v.get("column")) if v.get("column") else ""

    def apply(self, df, values, output=None):
        # Ön ek olarak kullanıldığı için sütun çakışma kontrolü farklı
        if not (output or "").strip():
            raise ValidationError("Ön ek boş olamaz.")
        return self.compute(df.copy(), values, output.strip())

    def compute(self, df, v, output):
        col = v["column"]
        if df[col].nunique() > 50:
            raise ValidationError("50'den fazla kategori var. Frekans encoding daha uygun olabilir.")
        dummies = pd.get_dummies(df[col], prefix=output, drop_first=bool(v.get("drop_first")), dtype=int)
        clash = [c for c in dummies.columns if c in df.columns]
        if clash:
            raise ValidationError(f"Bu sütunlar zaten var: {', '.join(clash[:3])}")
        df = pd.concat([df, dummies], axis=1)
        return df.drop(columns=[col]) if v.get("drop_original") else df


class FrequencyEncodingOperation(FeatureOperation):
    name = "Frekans encoding"
    category = "Kategorik / encoding"
    description = "Kategoriyi veri içindeki görülme oranıyla değiştirir. Çok kategorili sütunlar için iyi."

    def params(self, df):
        return [_col(flt=CAT), Param("normalize", "Oran olarak (0-1)", Kind.BOOL, True)]

    def suggest_name(self, v):
        return _join(v.get("column"), "freq") if v.get("column") else ""

    def compute(self, df, v, output):
        counts = df[v["column"]].value_counts(normalize=bool(v.get("normalize")))
        df[output] = df[v["column"]].map(counts)
        return df


class TargetEncodingOperation(FeatureOperation):
    name = "Target encoding"
    category = "Kategorik / encoding"
    description = ("Kategoriyi hedef değişkenin ortalamasıyla değiştirir. Tüm veriyle hesaplandığı için "
                   "test skorunu iyimser gösterebilir; dikkatli kullanın.")

    def params(self, df):
        return [_col(flt=CAT), _col("target", "Hedef sütun", NUM),
                Param("smoothing", "Düzeltme (m)", Kind.FLOAT, 10.0, min=0,
                      help="Az gözlemli kategorileri genel ortalamaya çeker.")]

    def suggest_name(self, v):
        return _join(v.get("column"), "te", v.get("target")) if v.get("column") else ""

    def compute(self, df, v, output):
        col, target, m = v["column"], v["target"], v["smoothing"]
        global_mean = df[target].mean()
        agg = df.groupby(col)[target].agg(["mean", "count"])
        smoothed = (agg["count"] * agg["mean"] + m * global_mean) / (agg["count"] + m)
        df[output] = df[col].map(smoothed).fillna(global_mean)
        return df


class RareCategoryOperation(FeatureOperation):
    name = "Seyrek kategorileri birleştir"
    category = "Kategorik / encoding"
    description = "Belirli oranın altında görülen kategorileri tek bir etikette toplar."

    def params(self, df):
        return [_col(flt=CAT), Param("threshold", "Eşik (%)", Kind.FLOAT, 1.0, min=0, max=100),
                Param("label", "Yeni etiket", Kind.TEXT, "Diğer")]

    def suggest_name(self, v):
        return _join(v.get("column"), "grouped") if v.get("column") else ""

    def compute(self, df, v, output):
        freq = df[v["column"]].value_counts(normalize=True) * 100
        rare = freq[freq < v["threshold"]].index
        s = df[v["column"]].astype(object)
        df[output] = s.where(~s.isin(rare), v["label"])
        return df


# =============================================================================
# Gruplama (binning)
# =============================================================================
class ManualBinningOperation(FeatureOperation):
    name = "Aralıklara böl (elle)"
    category = "Gruplama (binning)"
    description = "Aralık sınırlarını ve etiketleri siz belirleyin. Alt sınır için '-', üst sınır için '+' sonsuz demektir."

    def params(self, df):
        return [
            _col(flt=NUM),
            Param("bins", "Aralıklar", Kind.ROWS,
                  default=[{"start": "-", "end": "18", "label": "Genç"}, {"start": "18", "end": "+", "label": "Yetişkin"}],
                  fields=[("start", "Başlangıç", 8), ("end", "Bitiş", 8), ("label", "Etiket", 14)]),
        ]

    def suggest_name(self, v):
        return _join(v.get("column"), "binned") if v.get("column") else ""

    @staticmethod
    def build_edges(rows: List[Dict[str, str]]):
        parsed = []
        for i, row in enumerate(rows, 1):
            start, end, label = (str(row.get(k, "")).strip() for k in ("start", "end", "label"))
            if not (start and end and label):
                raise ValidationError(f"{i}. satırda boş alan var.")
            try:
                lo = -np.inf if start == "-" else float(start)
                hi = np.inf if end == "+" else float(end)
            except ValueError as exc:
                raise ValidationError(f"{i}. satır: sınırlar sayı ya da '-' / '+' olmalı.") from exc
            if lo >= hi:
                raise ValidationError(f"{i}. satır: başlangıç bitişten küçük olmalı.")
            parsed.append((lo, hi, label))
        if not parsed:
            raise ValidationError("En az bir aralık tanımlayın.")
        parsed.sort(key=lambda r: r[0])
        for (lo1, hi1, _), (lo2, _, label2) in zip(parsed, parsed[1:]):
            if hi1 != lo2:
                raise ValidationError(f"Aralıklar bitişik değil: '{label2}' {lo2:g} ile başlıyor, önceki {hi1:g} ile bitiyor.")
        edges = [parsed[0][0]] + [r[1] for r in parsed]
        labels = [r[2] for r in parsed]
        if len(set(labels)) != len(labels):
            raise ValidationError("Etiketler birbirinden farklı olmalı.")
        return edges, labels

    def compute(self, df, v, output):
        edges, labels = self.build_edges(v["bins"])
        df[output] = pd.cut(df[v["column"]], bins=edges, labels=labels, right=True, include_lowest=True)
        return df


class QuantileBinningOperation(FeatureOperation):
    name = "Eşit frekanslı gruplar (qcut)"
    category = "Gruplama (binning)"
    description = "Her grupta yaklaşık eşit sayıda gözlem olacak şekilde böler (ör. çeyrekler)."

    def params(self, df):
        return [_col(flt=NUM), Param("q", "Grup sayısı", Kind.INT, 4, min=2, max=100),
                Param("labels", "Etiketler (isteğe bağlı, virgülle)", Kind.TEXT, "", optional=True)]

    def suggest_name(self, v):
        return _join(v.get("column"), f"q{v.get('q')}") if v.get("column") else ""

    def compute(self, df, v, output):
        labels = _parse_labels(v.get("labels"), v["q"])
        df[output] = pd.qcut(df[v["column"]], q=v["q"], labels=labels, duplicates="drop") if labels is None \
            else pd.qcut(df[v["column"]], q=v["q"], labels=labels)
        return df


class EqualWidthBinningOperation(FeatureOperation):
    name = "Eşit genişlikli gruplar (cut)"
    category = "Gruplama (binning)"
    description = "Değer aralığını eşit genişlikte parçalara böler."

    def params(self, df):
        return [_col(flt=NUM), Param("bins", "Grup sayısı", Kind.INT, 5, min=2, max=100),
                Param("labels", "Etiketler (isteğe bağlı, virgülle)", Kind.TEXT, "", optional=True)]

    def suggest_name(self, v):
        return _join(v.get("column"), f"bin{v.get('bins')}") if v.get("column") else ""

    def compute(self, df, v, output):
        labels = _parse_labels(v.get("labels"), v["bins"])
        df[output] = pd.cut(df[v["column"]], bins=v["bins"], labels=labels, include_lowest=True)
        return df


def _parse_labels(text: Optional[str], expected: int):
    if not text:
        return None
    labels = [t.strip() for t in text.split(",") if t.strip()]
    if len(labels) != expected:
        raise ValidationError(f"{expected} etiket gerekli, {len(labels)} girildi.")
    return labels


class IndexBinningOperation(FeatureOperation):
    name = "Satır sırasına göre etiketle"
    category = "Gruplama (binning)"
    description = "Belirtilen satır numarasına kadar olan satırlara etiket verir (0'dan başlar). Kalanlar varsayılan etiketi alır."

    def params(self, df):
        return [
            Param("rules", "Kurallar", Kind.ROWS, default=[{"until": str(len(df) // 2), "label": "A"}],
                  fields=[("until", "Bu satıra kadar", 10), ("label", "Etiket", 14)]),
            Param("default", "Kalanlar için etiket", Kind.TEXT, "Diğer"),
        ]

    def suggest_name(self, v):
        return "row_group"

    def compute(self, df, v, output):
        rules = []
        for i, row in enumerate(v["rules"], 1):
            until, label = str(row.get("until", "")).strip(), str(row.get("label", "")).strip()
            if not until or not label:
                raise ValidationError(f"{i}. kuralda boş alan var.")
            try:
                rules.append((int(until), label))
            except ValueError as exc:
                raise ValidationError(f"{i}. kural: satır numarası tam sayı olmalı.") from exc
        rules.sort()
        if len({r[0] for r in rules}) != len(rules):
            raise ValidationError("Aynı satır numarası birden fazla kuralda kullanılamaz.")
        positions = np.arange(len(df))
        df[output] = np.select([positions <= r[0] for r in rules], [r[1] for r in rules], default=v["default"])
        return df


# =============================================================================
# Zaman serisi
# =============================================================================
class ShiftOperation(FeatureOperation):
    name = "Kaydırma (lag / lead)"
    category = "Zaman serisi"
    description = "Pozitif değer geçmişi (lag), negatif değer geleceği (lead) getirir."

    def params(self, df):
        return [_col(), Param("periods", "Periyot", Kind.INT, 1, min=-1000, max=1000),
                _col("group", "Grup (isteğe bağlı)", optional=True,
                     help="Seçilirse kaydırma her grup içinde ayrı yapılır.")]

    def suggest_name(self, v):
        if not v.get("column"):
            return ""
        p = v.get("periods") or 0
        return _join(v["column"], "lag" if p >= 0 else "lead", abs(p))

    def compute(self, df, v, output):
        if v.get("group"):
            df[output] = df.groupby(v["group"])[v["column"]].shift(v["periods"])
        else:
            df[output] = df[v["column"]].shift(v["periods"])
        return df


class DifferenceOperation(FeatureOperation):
    name = "Fark / yüzde değişim"
    category = "Zaman serisi"
    description = "Ardışık satırlar arasındaki farkı ya da yüzde değişimi hesaplar."

    def params(self, df):
        return [_col(flt=NUM), Param("periods", "Periyot", Kind.INT, 1, min=1),
                Param("kind", "Tür", Kind.CHOICE, "diff", choices=[("diff", "Fark"), ("pct", "Yüzde değişim")])]

    def suggest_name(self, v):
        return _join(v.get("column"), v.get("kind"), v.get("periods")) if v.get("column") else ""

    def compute(self, df, v, output):
        s = df[v["column"]]
        df[output] = s.diff(v["periods"]) if v["kind"] == "diff" else s.pct_change(v["periods"]) * 100
        return df


class RollingOperation(FeatureOperation):
    name = "Kayan pencere"
    category = "Zaman serisi"
    description = "Son N satırın ortalaması, toplamı, std vb. Seri başında eksik kalan pencereler kısmen hesaplanır."
    STATS = ["mean", "sum", "min", "max", "std", "median"]

    def params(self, df):
        return [_col(flt=NUM), Param("window", "Pencere", Kind.INT, 3, min=2, max=max(len(df), 2)),
                Param("stat", "İstatistik", Kind.CHOICE, "mean", choices=self.STATS)]

    def suggest_name(self, v):
        return _join(v.get("column"), "roll", v.get("stat"), v.get("window")) if v.get("column") else ""

    def compute(self, df, v, output):
        roller = df[v["column"]].rolling(window=v["window"], min_periods=1)
        df[output] = getattr(roller, v["stat"])()
        return df


class CumulativeOperation(FeatureOperation):
    name = "Kümülatif"
    category = "Zaman serisi"
    description = "Birikimli toplam, çarpım, maksimum ya da minimum."
    FUNCS = [("cumsum", "Toplam"), ("cumprod", "Çarpım"), ("cummax", "Maksimum"), ("cummin", "Minimum")]

    def params(self, df):
        return [_col(flt=NUM), Param("func", "Fonksiyon", Kind.CHOICE, "cumsum", choices=self.FUNCS)]

    def suggest_name(self, v):
        return _join(v.get("column"), v.get("func")) if v.get("column") else ""

    def compute(self, df, v, output):
        df[output] = getattr(df[v["column"]], v["func"])()
        return df


# =============================================================================
# Tarih
# =============================================================================
DATE_PARTS = {
    "year": ("Yıl", lambda s: s.dt.year),
    "month": ("Ay", lambda s: s.dt.month),
    "day": ("Gün", lambda s: s.dt.day),
    "hour": ("Saat", lambda s: s.dt.hour),
    "minute": ("Dakika", lambda s: s.dt.minute),
    "second": ("Saniye", lambda s: s.dt.second),
    "dayofweek": ("Haftanın günü", lambda s: s.dt.dayofweek),
    "weekofyear": ("Yılın haftası", lambda s: s.dt.isocalendar().week.astype("Int64")),
    "quarter": ("Çeyrek", lambda s: s.dt.quarter),
    "is_weekend": ("Hafta sonu mu", lambda s: (s.dt.dayofweek >= 5).astype("Int64")),
    "dayofyear": ("Yılın günü", lambda s: s.dt.dayofyear),
}


def to_datetime(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    converted = pd.to_datetime(series, errors="coerce", format="mixed")
    if converted.isna().all():
        converted = pd.to_datetime(series, errors="coerce", format="mixed", dayfirst=True)
    if converted.isna().all():
        raise ValidationError(f"'{series.name}' sütunundaki tarih biçimi tanınamadı.")
    return converted


class DateSplitOperation(FeatureOperation):
    name = "Tarih parçala"
    category = "Tarih"
    description = "Tarih sütunundan yıl, ay, gün, hafta sonu gibi parçalar çıkarır. Sütun adları otomatik."
    needs_output_name = False

    def params(self, df):
        return [_col(flt=ColumnFilter.DATETIME_LIKE),
                Param("parts", "Parçalar", Kind.MULTICHOICE, default=["year", "month", "day"],
                      choices=[(k, v[0]) for k, v in DATE_PARTS.items()])]

    def compute(self, df, v, output):
        if not v.get("parts"):
            raise ValidationError("En az bir parça seçin.")
        dates = to_datetime(df[v["column"]])
        for part in v["parts"]:
            name = f"{v['column']}_{part}"
            if name in df.columns:
                raise ValidationError(f"'{name}' sütunu zaten var.")
            df[name] = DATE_PARTS[part][1](dates)
        return df


class DateDiffOperation(FeatureOperation):
    name = "Tarih farkı"
    category = "Tarih"
    description = "İki tarih arasındaki farkı ya da bir referans tarihten geçen süreyi hesaplar."
    UNITS = {"days": ("Gün", 86400), "hours": ("Saat", 3600), "weeks": ("Hafta", 604800), "years": ("Yıl", 31557600)}

    def params(self, df):
        return [
            _col("end", "Tarih", ColumnFilter.DATETIME_LIKE),
            Param("ref_type", "Karşılaştır", Kind.CHOICE, "column",
                  choices=[("column", "Başka bir tarih sütunu"), ("fixed", "Sabit tarih")]),
            _col("start", "Başlangıç sütunu", ColumnFilter.DATETIME_LIKE, visible_when={"ref_type": ("column",)}),
            Param("ref_date", "Sabit tarih (YYYY-AA-GG)", Kind.TEXT, "2020-01-01", visible_when={"ref_type": ("fixed",)}),
            Param("unit", "Birim", Kind.CHOICE, "days", choices=[(k, v[0]) for k, v in self.UNITS.items()]),
        ]

    def suggest_name(self, v):
        return _join(v.get("end"), "diff", v.get("unit")) if v.get("end") else ""

    def compute(self, df, v, output):
        end = to_datetime(df[v["end"]])
        if v["ref_type"] == "column":
            start = to_datetime(df[v["start"]])
        else:
            try:
                start = pd.Timestamp(v["ref_date"])
            except ValueError as exc:
                raise ValidationError("Sabit tarih biçimi geçersiz.") from exc
            if end.dt.tz is not None and start.tz is None:
                start = start.tz_localize(end.dt.tz)
        df[output] = (end - start).dt.total_seconds() / self.UNITS[v["unit"]][1]
        return df


# =============================================================================
# Grup istatistikleri
# =============================================================================
class GroupAggregateOperation(FeatureOperation):
    name = "Grup istatistiği"
    category = "Grup istatistikleri"
    description = "Her satıra kendi grubunun istatistiğini yazar (ör. şehir bazında ortalama gelir)."
    STATS = ["mean", "median", "sum", "min", "max", "std", "count", "nunique"]

    def params(self, df):
        return [_col("group", "Grup sütunu"), _col("value", "Değer sütunu"),
                Param("stat", "İstatistik", Kind.CHOICE, "mean", choices=self.STATS),
                Param("relative", "Grup ortalamasından farkı al", Kind.BOOL, False,
                      visible_when={"stat": ("mean", "median")})]

    def suggest_name(self, v):
        if not (v.get("group") and v.get("value")):
            return ""
        return _join(v["value"], v.get("stat"), "by", v["group"]) + ("_dev" if v.get("relative") else "")

    def compute(self, df, v, output):
        if v["stat"] not in ("count", "nunique"):
            require_numeric(df, v["value"])
        agg = df.groupby(v["group"])[v["value"]].transform(v["stat"])
        df[output] = df[v["value"]] - agg if v.get("relative") else agg
        return df


# =============================================================================
# Metin
# =============================================================================
class TextLengthOperation(FeatureOperation):
    name = "Metin uzunluğu / kelime sayısı"
    category = "Metin"
    description = "Karakter ya da kelime sayısını hesaplar."

    def params(self, df):
        return [_col(flt=CAT), Param("unit", "Ölçü", Kind.CHOICE, "chars",
                                     choices=[("chars", "Karakter"), ("words", "Kelime")])]

    def suggest_name(self, v):
        return _join(v.get("column"), "len" if v.get("unit") == "chars" else "words") if v.get("column") else ""

    def compute(self, df, v, output):
        text = df[v["column"]].astype("string")
        df[output] = text.str.len() if v["unit"] == "chars" else text.str.split().str.len()
        return df


class TextContainsOperation(FeatureOperation):
    name = "Metin içeriyor mu"
    category = "Metin"
    description = "Metin belirtilen ifadeyi içeriyorsa 1, içermiyorsa 0."

    def params(self, df):
        return [_col(flt=CAT), Param("pattern", "Aranan ifade", Kind.TEXT, ""),
                Param("regex", "Regex olarak yorumla", Kind.BOOL, False),
                Param("case", "Büyük/küçük harf duyarlı", Kind.BOOL, False)]

    def suggest_name(self, v):
        return _join(v.get("column"), "has", v.get("pattern")) if v.get("column") and v.get("pattern") else ""

    def compute(self, df, v, output):
        try:
            hit = df[v["column"]].astype("string").str.contains(v["pattern"], case=bool(v.get("case")),
                                                                regex=bool(v.get("regex")))
        except Exception as exc:  # hatalı regex
            raise ValidationError(f"İfade geçersiz: {exc}") from exc
        df[output] = hit.fillna(False).astype(int)
        return df


class TextExtractOperation(FeatureOperation):
    name = "Regex ile parça çıkar"
    category = "Metin"
    description = "İlk yakalama grubunu yeni sütuna yazar. Ör: (\\d+) metindeki ilk sayıyı alır."

    def params(self, df):
        return [_col(flt=CAT), Param("pattern", "Desen", Kind.TEXT, r"(\d+)"),
                Param("numeric", "Sayıya çevir", Kind.BOOL, False)]

    def suggest_name(self, v):
        return _join(v.get("column"), "extract") if v.get("column") else ""

    def compute(self, df, v, output):
        try:
            extracted = df[v["column"]].astype("string").str.extract(v["pattern"], expand=False)
        except Exception as exc:
            raise ValidationError(f"Desen geçersiz: {exc}") from exc
        if isinstance(extracted, pd.DataFrame):
            extracted = extracted.iloc[:, 0]
        df[output] = pd.to_numeric(extracted, errors="coerce") if v.get("numeric") else extracted
        return df


class TextCaseOperation(FeatureOperation):
    name = "Metin temizle"
    category = "Metin"
    description = "Küçük/büyük harfe çevirir ve baştaki-sondaki boşlukları siler."
    MODES = [("lower", "küçük harf"), ("upper", "BÜYÜK HARF"), ("title", "Baş Harfler Büyük"), ("strip", "Sadece boşluk sil")]

    def params(self, df):
        return [_col(flt=CAT), Param("mode", "Dönüşüm", Kind.CHOICE, "lower", choices=self.MODES)]

    def suggest_name(self, v):
        return _join(v.get("column"), "clean") if v.get("column") else ""

    def compute(self, df, v, output):
        text = df[v["column"]].astype("string").str.strip()
        df[output] = text if v["mode"] == "strip" else getattr(text.str, v["mode"])()
        return df
