"""Somut grafik tipleri."""
from __future__ import annotations


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from ..core.exceptions import ValidationError
from ..utils.columns import numeric_columns
from ..utils.params import ColumnFilter, Kind, Param
from .base import PlotType, require, top_categories

NUM = ColumnFilter.NUMERIC
CAT = ColumnFilter.CATEGORICAL


def col(name, label, flt=ColumnFilter.ANY, optional=False, **kw) -> Param:
    return Param(name, label, Kind.COLUMN, column_filter=flt, optional=optional, **kw)


def hue(label="Renk (hue)") -> Param:
    return col("hue", label, optional=True, help="Kategorilere göre renklendirir.")


def top_n(default=20) -> Param:
    return Param("top_n", "En çok N kategori", Kind.INT, default, min=1, max=500,
                 help="Çok kategorili sütunlarda grafiği okunur tutar.")


def _hue_order(df, v):
    return top_categories(df[v["hue"]], 12) if v.get("hue") else None


def _hue_df(df, v):
    """Hue için en fazla 12 kategori kullan; kalan satırları çıkar."""
    if v.get("hue"):
        return df[df[v["hue"]].isin(_hue_order(df, v))]
    return df


class BarPlot(PlotType):
    name = "Sütun / bar"
    description = "Kategorilerin frekansını ya da bir sayısal değişkenin grup ortalamasını gösterir."

    def params(self, df):
        return [
            col("x", "Kategori"),
            Param("mode", "Değer", Kind.CHOICE, "count",
                  choices=[("count", "Frekans"), ("agg", "Sayısal sütunun özeti")]),
            col("y", "Sayısal sütun", NUM, visible_when={"mode": ("agg",)}),
            Param("agg", "Özet", Kind.CHOICE, "mean", choices=["mean", "median", "sum", "min", "max"],
                  visible_when={"mode": ("agg",)}),
            hue(),
            Param("orient", "Yön", Kind.CHOICE, "v", choices=[("v", "Dikey"), ("h", "Yatay")]),
            top_n(),
        ]

    def draw(self, ax, df, v):
        require(v, "x")
        order = top_categories(df[v["x"]], v.get("top_n"))
        data = _hue_df(df[df[v["x"]].isin(order)], v)
        horizontal = v.get("orient") == "h"
        cat_axis = {"y" if horizontal else "x": v["x"]}
        if v.get("mode") == "agg":
            require(v, "y")
            if not v.get("hue"):
                order = data.groupby(v["x"])[v["y"]].agg(v["agg"]).sort_values(ascending=False).index.tolist()
            val_axis = {"x" if horizontal else "y": v["y"]}
            sns.barplot(data=data, **cat_axis, **val_axis, hue=v.get("hue"), order=order,
                        hue_order=_hue_order(df, v), estimator=v["agg"], errorbar=None, ax=ax)
        else:
            sns.countplot(data=data, **cat_axis, hue=v.get("hue"), order=order,
                          hue_order=_hue_order(df, v), ax=ax)
            for container in ax.containers:
                ax.bar_label(container, fontsize=7, padding=1)

    def default_title(self, v):
        return f"{v.get('y')} ({v.get('agg')}) / {v.get('x')}" if v.get("mode") == "agg" else f"{v.get('x')} frekansı"


class LinePlot(PlotType):
    name = "Çizgi"
    description = "Sıralı ya da zamana bağlı değişimi gösterir. Aynı x için birden fazla değer varsa ortalama ve güven aralığı çizilir."

    def params(self, df):
        return [col("x", "X ekseni"), col("y", "Y ekseni", NUM), hue(),
                Param("ci", "Güven aralığını göster", Kind.BOOL, False),
                Param("markers", "Noktaları işaretle", Kind.BOOL, False)]

    def draw(self, ax, df, v):
        require(v, "x", "y")
        data = _hue_df(df, v)
        if pd.api.types.is_object_dtype(data[v["x"]]):
            data = data.sort_values(v["x"])
        sns.lineplot(data=data, x=v["x"], y=v["y"], hue=v.get("hue"), hue_order=_hue_order(df, v),
                     errorbar=("ci", 95) if v.get("ci") else None,
                     marker="o" if v.get("markers") else None, ax=ax)

    def default_title(self, v):
        return f"{v.get('y')} - {v.get('x')}"


class ScatterPlot(PlotType):
    name = "Saçılım (scatter)"
    description = "İki sayısal değişken arasındaki ilişkiyi gösterir."

    def params(self, df):
        return [col("x", "X ekseni", NUM), col("y", "Y ekseni", NUM), hue(),
                col("size", "Nokta boyutu", NUM, optional=True),
                Param("alpha", "Saydamlık", Kind.FLOAT, 0.7, min=0.05, max=1)]

    def draw(self, ax, df, v):
        require(v, "x", "y")
        sns.scatterplot(data=_hue_df(df, v), x=v["x"], y=v["y"], hue=v.get("hue"), size=v.get("size"),
                        hue_order=_hue_order(df, v), alpha=v.get("alpha", 0.7), ax=ax)

    def default_title(self, v):
        return f"{v.get('y')} - {v.get('x')}"


class RegressionPlot(PlotType):
    name = "Regresyon çizgisi"
    description = "Saçılım grafiğine doğrusal ya da polinom uyum çizgisi ekler."

    def params(self, df):
        return [col("x", "X ekseni", NUM), col("y", "Y ekseni", NUM),
                Param("order", "Polinom derecesi", Kind.INT, 1, min=1, max=5),
                Param("lowess", "LOWESS (yerel düzgünleştirme)", Kind.BOOL, False,
                      help="statsmodels kurulu olmalı.")]

    def draw(self, ax, df, v):
        require(v, "x", "y")
        sns.regplot(data=df, x=v["x"], y=v["y"], order=v.get("order", 1), lowess=bool(v.get("lowess")),
                    scatter_kws={"alpha": 0.5, "s": 15}, line_kws={"color": "crimson"}, ax=ax)
        r = df[[v["x"], v["y"]]].dropna().corr().iloc[0, 1]
        ax.text(0.02, 0.96, f"r = {r:.3f}", transform=ax.transAxes, va="top",
                bbox=dict(boxstyle="round", fc="white", alpha=0.8))

    def default_title(self, v):
        return f"{v.get('y')} ~ {v.get('x')}"


class HistogramPlot(PlotType):
    name = "Histogram"
    description = "Sayısal bir değişkenin dağılımı."

    def params(self, df):
        return [col("x", "Sütun", NUM), Param("bins", "Kutu sayısı", Kind.INT, 30, min=2, max=300),
                Param("kde", "Yoğunluk eğrisi", Kind.BOOL, True), hue(),
                Param("stat", "Y ekseni", Kind.CHOICE, "count",
                      choices=[("count", "Adet"), ("percent", "Yüzde"), ("density", "Yoğunluk")])]

    def draw(self, ax, df, v):
        require(v, "x")
        sns.histplot(data=_hue_df(df, v), x=v["x"], bins=v.get("bins", 30), kde=bool(v.get("kde")),
                     hue=v.get("hue"), hue_order=_hue_order(df, v), stat=v.get("stat", "count"),
                     element="step" if v.get("hue") else "bars", ax=ax)
        mean = df[v["x"]].mean()
        ax.axvline(mean, color="crimson", ls="--", lw=1, label=f"ortalama {mean:.3g}")
        ax.axvline(df[v["x"]].median(), color="black", ls=":", lw=1, label="medyan")
        handles, labels = ax.get_legend_handles_labels()
        if handles and not v.get("hue"):
            ax.legend(fontsize=8)

    def default_title(self, v):
        return f"{v.get('x')} dağılımı"


class KdePlot(PlotType):
    name = "Yoğunluk (KDE)"
    description = "Dağılımların şeklini düzgün eğriyle karşılaştırmak için."

    def params(self, df):
        return [col("x", "Sütun", NUM), hue(), Param("fill", "Altını doldur", Kind.BOOL, True)]

    def draw(self, ax, df, v):
        require(v, "x")
        sns.kdeplot(data=_hue_df(df, v), x=v["x"], hue=v.get("hue"), hue_order=_hue_order(df, v),
                    fill=bool(v.get("fill")), common_norm=False, ax=ax)

    def default_title(self, v):
        return f"{v.get('x')} yoğunluğu"


class EcdfPlot(PlotType):
    name = "Kümülatif dağılım (ECDF)"
    description = "Her değerin altında kalan gözlem oranı. Grupları kıyaslamada histogramdan daha net."

    def params(self, df):
        return [col("x", "Sütun", NUM), hue()]

    def draw(self, ax, df, v):
        require(v, "x")
        sns.ecdfplot(data=_hue_df(df, v), x=v["x"], hue=v.get("hue"), hue_order=_hue_order(df, v), ax=ax)


class BoxPlot(PlotType):
    name = "Kutu (box plot)"
    description = "Medyan, çeyrekler ve aykırı değerler. Grup seçilirse gruplar yan yana karşılaştırılır."
    kind = "box"

    def params(self, df):
        return [col("value", "Sayısal sütun", NUM), col("group", "Grup", optional=True), hue(),
                Param("orient", "Yön", Kind.CHOICE, "v", choices=[("v", "Dikey"), ("h", "Yatay")]),
                top_n(15)]

    def _axes(self, df, v):
        horizontal = v.get("orient") == "h"
        axes = {("x" if horizontal else "y"): v["value"]}
        order = None
        if v.get("group"):
            axes["y" if horizontal else "x"] = v["group"]
            order = top_categories(df[v["group"]], v.get("top_n"))
            df = df[df[v["group"]].isin(order)]
        return df, axes, order

    def draw(self, ax, df, v):
        require(v, "value")
        data, axes, order = self._axes(_hue_df(df, v), v)
        sns.boxplot(data=data, **axes, hue=v.get("hue"), order=order, hue_order=_hue_order(df, v), ax=ax)

    def default_title(self, v):
        return f"{v.get('value')}" + (f" / {v.get('group')}" if v.get("group") else "")


class ViolinPlot(BoxPlot):
    name = "Keman (violin)"
    description = "Kutu grafiğine dağılım şeklini ekler."

    def params(self, df):
        return super().params(df) + [Param("inner", "İç gösterim", Kind.CHOICE, "box",
                                           choices=["box", "quart", "point", "stick"])]

    def draw(self, ax, df, v):
        require(v, "value")
        data, axes, order = self._axes(_hue_df(df, v), v)
        sns.violinplot(data=data, **axes, hue=v.get("hue"), order=order, hue_order=_hue_order(df, v),
                       inner=v.get("inner", "box"), ax=ax)


class StripPlot(BoxPlot):
    name = "Nokta dağılımı (strip / swarm)"
    description = "Her gözlemi tek tek gösterir. Küçük veri setlerinde kutu grafiğine iyi bir tamamlayıcı."

    def params(self, df):
        return super().params(df) + [Param("style", "Tür", Kind.CHOICE, "strip", choices=["strip", "swarm"])]

    def draw(self, ax, df, v):
        require(v, "value")
        data, axes, order = self._axes(_hue_df(df, v), v)
        if v.get("style") == "swarm" and len(data) > 2000:
            raise ValidationError("Swarm için en fazla 2000 satır. Örnek boyutunu düşürün ya da strip kullanın.")
        func = sns.swarmplot if v.get("style") == "swarm" else sns.stripplot
        func(data=data, **axes, hue=v.get("hue"), order=order, hue_order=_hue_order(df, v), size=3, ax=ax)


class PiePlot(PlotType):
    name = "Pasta"
    description = "Az sayıda kategorinin oranları. Kalan kategoriler 'Diğer' altında toplanır."

    def params(self, df):
        return [col("x", "Kategori"), top_n(8), Param("donut", "Halka", Kind.BOOL, False)]

    def draw(self, ax, df, v):
        require(v, "x")
        counts = df[v["x"]].value_counts()
        n = v.get("top_n") or 8
        if len(counts) > n:
            counts = pd.concat([counts.iloc[:n], pd.Series({"Diğer": counts.iloc[n:].sum()})])
        wedge = {"width": 0.45} if v.get("donut") else None
        ax.pie(counts.values, labels=counts.index.astype(str), autopct="%1.1f%%", startangle=90,
               wedgeprops=wedge, textprops={"fontsize": 8})
        ax.axis("equal")

    def default_title(self, v):
        return f"{v.get('x')} oranları"


class CrosstabHeatmap(PlotType):
    name = "Isı haritası (çapraz tablo)"
    description = "İki kategorinin kesişim sayıları ya da bir sayısal değerin ortalaması."

    def params(self, df):
        return [col("x", "Sütunlar (x)"), col("y", "Satırlar (y)"),
                col("value", "Değer (isteğe bağlı)", NUM, optional=True),
                Param("agg", "Özet", Kind.CHOICE, "mean", choices=["mean", "sum", "median"]),
                Param("normalize", "Satıra göre yüzde", Kind.BOOL, False), top_n(20)]

    def draw(self, ax, df, v):
        require(v, "x", "y")
        n = v.get("top_n")
        data = df[df[v["x"]].isin(top_categories(df[v["x"]], n)) & df[v["y"]].isin(top_categories(df[v["y"]], n))]
        if v.get("value"):
            table = data.pivot_table(index=v["y"], columns=v["x"], values=v["value"], aggfunc=v.get("agg", "mean"))
            fmt = ".2f"
        else:
            table = pd.crosstab(data[v["y"]], data[v["x"]], normalize="index" if v.get("normalize") else False)
            fmt = ".1%" if v.get("normalize") else "d"
        sns.heatmap(table, annot=table.size <= 400, fmt=fmt, cmap="YlGnBu", ax=ax, cbar_kws={"shrink": 0.8})

    def default_title(self, v):
        return f"{v.get('y')} × {v.get('x')}"


class CorrelationHeatmap(PlotType):
    name = "Korelasyon ısı haritası"
    description = "Sayısal sütunlar arası korelasyon. Sütun seçmezseniz hepsi kullanılır."

    def params(self, df):
        return [Param("columns", "Sütunlar (isteğe bağlı)", Kind.COLUMNS, column_filter=NUM, optional=True),
                Param("method", "Yöntem", Kind.CHOICE, "pearson", choices=["pearson", "spearman", "kendall"]),
                Param("triangle", "Sadece alt üçgen", Kind.BOOL, True)]

    def _corr(self, df, v):
        cols = v.get("columns") or numeric_columns(df)
        data = df[cols]
        data = data.loc[:, data.nunique() > 1]
        if data.shape[1] < 2:
            raise ValidationError("Değişkenliği olan en az 2 sayısal sütun gerekli.")
        return data.corr(method=v.get("method", "pearson"))

    def draw(self, ax, df, v):
        corr = self._corr(df, v)
        mask = np.triu(np.ones_like(corr, dtype=bool), k=1) if v.get("triangle") else None
        sns.heatmap(corr, mask=mask, annot=len(corr) <= 15, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                    center=0, square=True, ax=ax, cbar_kws={"shrink": 0.8}, annot_kws={"size": 7})

    def default_title(self, v):
        return f"Korelasyon ({v.get('method', 'pearson')})"


class ClusterCorrelation(CorrelationHeatmap):
    name = "Kümelenmiş korelasyon"
    description = "Benzer davranan değişkenleri yan yana dizer (clustermap)."
    figure_level = True

    def params(self, df):
        return super().params(df)[:2]

    def make_figure(self, df, v):
        corr = self._corr(df, v)
        grid = sns.clustermap(corr, method="complete", cmap="RdBu_r", vmin=-1, vmax=1, center=0,
                              annot=len(corr) <= 15, fmt=".2f", annot_kws={"size": 7}, figsize=(8, 7))
        plt.setp(grid.ax_heatmap.get_xticklabels(), rotation=60, ha="right")
        return grid.figure


class MissingMap(PlotType):
    name = "Eksik değer haritası"
    description = "Hangi satır ve sütunlarda eksik değer olduğunu gösterir. Desenler eksikliğin rastgele olup olmadığına dair ipucu verir."

    def params(self, df):
        return [Param("only_missing", "Sadece eksik içeren sütunlar", Kind.BOOL, True)]

    def draw(self, ax, df, v):
        data = df.isna()
        if v.get("only_missing"):
            data = data.loc[:, data.any()]
        if data.shape[1] == 0:
            raise ValidationError("Veride eksik değer yok.")
        ax.imshow(data.values.T, aspect="auto", interpolation="nearest", cmap="Greys")
        ax.set_yticks(range(data.shape[1]))
        pct = data.mean() * 100
        ax.set_yticklabels([f"{c} ({p:.1f}%)" for c, p in pct.items()], fontsize=8)
        ax.set_xlabel("Satır")

    def default_title(self, v):
        return "Eksik değerler (siyah = eksik)"


class QQPlot(PlotType):
    name = "Q-Q grafiği"
    description = "Noktalar çizgiye yakınsa dağılım normale yakındır."

    def params(self, df):
        return [col("x", "Sütun", NUM)]

    def draw(self, ax, df, v):
        require(v, "x")
        stats.probplot(df[v["x"]].dropna(), dist="norm", plot=ax)
        ax.get_lines()[0].set_markersize(3)

    def default_title(self, v):
        return f"{v.get('x')} Q-Q (normal)"


class PairPlot(PlotType):
    name = "Pairplot"
    description = "Sayısal sütunların ikili ilişkileri. Çok sütunda yavaşlar; 8 sütunla sınırlıdır."
    figure_level = True
    MAX_ROWS = 3000

    def params(self, df):
        return [Param("columns", "Sütunlar (isteğe bağlı)", Kind.COLUMNS, column_filter=NUM, optional=True),
                hue(), Param("kind", "Tür", Kind.CHOICE, "scatter", choices=["scatter", "reg", "kde", "hist"]),
                Param("corner", "Sadece alt üçgen", Kind.BOOL, True)]

    def make_figure(self, df, v):
        cols = list(v.get("columns") or numeric_columns(df)[:6])
        if len(cols) > 8:
            raise ValidationError("En fazla 8 sütun seçin.")
        if len(cols) < 2:
            raise ValidationError("En az 2 sayısal sütun gerekli.")
        data = _hue_df(df, v)
        data = data[cols + ([v["hue"]] if v.get("hue") and v["hue"] not in cols else [])]
        if len(data) > self.MAX_ROWS:
            data = data.sample(self.MAX_ROWS, random_state=0)
        grid = sns.pairplot(data, vars=cols, hue=v.get("hue"), kind=v.get("kind", "scatter"),
                            corner=bool(v.get("corner")), height=1.8, plot_kws=None)
        return grid.figure


class JointPlot(PlotType):
    name = "Jointplot"
    description = "İki değişkenin ilişkisi ve kenarlarda her birinin dağılımı."
    figure_level = True

    def params(self, df):
        return [col("x", "X ekseni", NUM), col("y", "Y ekseni", NUM),
                Param("kind", "Tür", Kind.CHOICE, "scatter", choices=["scatter", "hist", "hex", "kde", "reg", "resid"]),
                hue("Renk (scatter/kde/hist)")]

    def make_figure(self, df, v):
        require(v, "x", "y")
        kind = v.get("kind", "scatter")
        use_hue = v.get("hue") if kind in ("scatter", "kde", "hist") else None
        data = _hue_df(df, {"hue": use_hue}) if use_hue else df
        grid = sns.jointplot(data=data, x=v["x"], y=v["y"], kind=kind, hue=use_hue, height=6)
        return grid.figure
