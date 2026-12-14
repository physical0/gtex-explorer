"""Explore the deployed panel and the saved panels from all CV fits."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from gtex_explorer.display import METHODS, SCORE_LABELS, count, decimal, method_name, percent
from gtex_explorer.experiments.gene_panels import cv_gene_panel
from gtex_explorer.platform.cloud.media import download_button
from gtex_explorer.ui.components.selector_diagnostics import (
    render_diagnostic_details,
    render_selector_metrics,
    render_stability_details,
)
from gtex_explorer.ui.shell.theme import page_style


def render_gene_page(tables: dict) -> None:
    """Show the gene panels of the thesis experiment."""
    st.markdown(page_style("genes"), unsafe_allow_html=True)
    st.markdown('<div class="gene-page-marker"></div>', unsafe_allow_html=True)
    st.title("Panel gen eksperimen")
    st.caption(
        "Model final: panel dari pelatihan ulang pada data development (langkah 5 alur eksperimen di Ringkasan). "
        "Cross-validation: panel setiap fold (langkah 3)."
    )

    # Choose where the panel comes from.
    source = st.radio(
        "Sumber panel",
        ["Model final", "Cross-validation"],
        horizontal=True,
        key="gene_panel_source",
    )
    summary = tables["run_summary"]
    baseline = False
    fit = None

    # Load the panel: the final model's, or one CV fold's.
    if source == "Model final":
        genes = tables["selected_genes"].copy()
        selector = summary["best_selector_id"]
        c_value = summary.get("best_l1_c")
        context = f"Data development: {count(summary['development_samples'])} sampel - {count(summary['development_donors'])} donor"
    else:
        rankings = tables.get("cv_gene_rankings", pd.DataFrame())
        if rankings.empty:
            st.warning(
                "Panel CV belum diekspor. Jalankan export_cv_gene_panels.py dari checkpoint eksperimen yang sudah selesai."
            )
            return
        fits = tables["cv_folds"]
        choices = summary["selector_ids"] + [summary["baseline_id"]]
        labels = (
            tables["cv_summary"].dropna(subset=["selector_id"]).set_index("selector_id")["selector_label"].to_dict()
        )
        labels[summary["baseline_id"]] = METHODS["baseline"]
        controls = st.columns([2, 1, 1])
        selector = controls[0].selectbox(
            "Metode seleksi fitur",
            choices,
            format_func=lambda value: labels[value],
            index=choices.index(summary["best_selector_id"]),
            key="gene_cv_method",
        )
        baseline = selector == summary["baseline_id"]
        method_fits = fits.loc[fits["configuration_id"].eq(selector) if baseline else fits["selector_id"].eq(selector)]
        counts = sorted(method_fits["genes"].astype(int).unique().tolist())
        top_k = controls[1].selectbox(
            "Top-k gen",
            counts,
            index=counts.index(summary["best_feature_count"]) if summary["best_feature_count"] in counts else 0,
            format_func=count,
            key="gene_cv_count",
        )
        folds = sorted(method_fits["fold"].astype(int).unique().tolist())
        fold = controls[2].selectbox("Fold", folds, key="gene_cv_fold")
        matching_fits = method_fits.loc[method_fits["genes"].eq(top_k) & method_fits["fold"].eq(fold)]
        if len(matching_fits) != 1:
            st.error("Konfigurasi/fold tidak tersedia atau duplikat pada hasil CV.")
            return
        fit = matching_fits.iloc[0]
        genes = cv_gene_panel(rankings, fit)
        c_value = fit.get("l1_c")
        context = f"Data training dan data validation fold {fold}"
        # All selectors and the baseline share these saved CV partitions.
        fold_metadata = tables.get("selector_diagnostics", {}).get("anova_summary", pd.DataFrame())
        if not fold_metadata.empty:
            sizes = fold_metadata.loc[fold_metadata["fold"].eq(fold), "training_samples"].dropna().unique()
            if len(sizes) == 1 and 0 < int(sizes[0]) < int(summary["development_samples"]):
                training_samples = int(sizes[0])
                validation_samples = int(summary["development_samples"]) - training_samples
                context = f"Data training: {count(training_samples)} sampel - Data validation: {count(validation_samples)} sampel"

    # Summary of the chosen panel, its method named as on every other page.
    is_l1 = selector.startswith("l1_")
    selection = "baseline" if baseline else "l1" if is_l1 else selector
    pills = [method_name(selection, l1_c=c_value), f"{count(len(genes))} gen", "XGBoost"]
    if fit is not None:
        pills.append(f"Fold {int(fit['fold'])}")
    st.markdown(
        '<div class="gene-identity">' + ", ".join(f"<strong>{html.escape(pill)}</strong>" for pill in pills) + "</div>",
        unsafe_allow_html=True,
    )
    st.caption(context)
    if fit is not None:
        if not baseline:
            zero_count = (
                int(fit["zero_scores_in_top_k"])
                if pd.notna(fit.get("zero_scores_in_top_k"))
                else int(genes["selection_score"].le(0).sum())
            )
            if zero_count:
                zero_label, count_label = count(zero_count), count(len(genes))
                interpretation = (
                    "Jumlah gen berkoefisien nonzero kurang dari top-k pada fold ini. "
                    if is_l1
                    else "Jumlah gen berskor positif kurang dari top-k pada fold ini. "
                )
                st.warning(
                    interpretation
                    + f"{zero_label} dari {count_label} gen dalam top-k memiliki skor nol menurut batas numerik eksperimen. "
                    "Gen tersebut tetap masuk matriks fit untuk memenuhi jumlah top-k, "
                    "tetapi tidak dihitung sebagai gen berskor nonzero oleh selektor. Urutan skor seri mengikuti aturan eksperimen."
                )
            if not bool(fit["eligible_for_primary_comparison"]):
                st.caption(
                    "Konfigurasi ini tersimpan untuk pemeriksaan, tetapi tidak memenuhi syarat perbandingan utama pada eksperimen."
                )

    # Tabs for the gene list, the diagnostics, and stability across folds.
    tab_labels = ["Daftar gen", "Kinerja XGBoost" if baseline else "Diagnostik metode"]
    if fit is not None and not baseline:
        tab_labels.append("Stabilitas antar-fold")
    tabs = st.tabs(tab_labels)

    # Gene list with search, filters, and download.
    with tabs[0]:
        heading, download = st.columns([4, 1])
        heading.subheader("Gen kandidat" if baseline else "Gen terpilih")
        download_slot = download.container()
        filters = st.columns([2, 1, 1] if is_l1 else [3, 1])
        if baseline:
            search_help = (
                "Pencarian mengikuti jumlah gen yang ditampilkan di halaman ini. "
                "Naikkan jumlah gen ditampilkan untuk mencari lebih jauh dalam panel."
            )
        elif is_l1:
            search_help = (
                "Pencarian mengikuti rentang peringkat dan filter kelas dominan di halaman ini. "
                "Naikkan peringkat maksimum untuk mencari lebih jauh dalam panel."
            )
        else:
            search_help = (
                "Pencarian mengikuti rentang peringkat di halaman ini. "
                "Naikkan peringkat maksimum untuk mencari lebih jauh dalam panel."
            )
        query = filters[0].text_input(
            "Cari ID gen atau kelas dominan" if is_l1 else "Cari ID gen",
            placeholder="Contoh: ENSG00000170549",
            key="gene_panel_search",
            help=search_help,
        )
        max_rank = filters[1].number_input(
            "Jumlah gen ditampilkan" if baseline else "Peringkat maksimum",
            min_value=1,
            max_value=len(genes),
            value=min(100, len(genes)),
            step=25,
            key=f"gene_panel_limit_{source}_{selector}_{len(genes)}",
        )
        dominant = "Semua"
        if is_l1:
            options = ["Semua"] + sorted(genes["dominant_tissue"].dropna().unique().tolist())
            if genes["dominant_tissue"].isna().any():
                options.append("Tanpa koefisien nonzero")
            dominant = filters[2].selectbox("Kelas dominan (koefisien)", options, key="gene_panel_dominant")

        filtered = (
            genes.head(int(max_rank)).copy() if baseline else genes.loc[genes["selection_rank"].le(max_rank)].copy()
        )
        if query:
            matches = filtered["gene"].astype(str).str.contains(query, case=False, regex=False)
            if is_l1:
                matches |= filtered["dominant_tissue"].fillna("").str.contains(query, case=False, regex=False)
            filtered = filtered.loc[matches]
        if dominant != "Semua":
            filtered = filtered.loc[
                (
                    filtered["dominant_tissue"].isna()
                    if dominant == "Tanpa koefisien nonzero"
                    else filtered["dominant_tissue"].eq(dominant)
                )
            ]
        status = f"Menampilkan {count(len(filtered))} dari {count(len(genes))} gen"
        if not baseline and not query and dominant == "Semua":
            status += f" - Peringkat 1–{count(max_rank)}"
        elif not baseline:
            status += f" dalam peringkat 1–{count(max_rank)}"
        st.caption(status)
        columns = ["gene"] if baseline else ["selection_rank", "gene", "selection_score"]
        if is_l1:
            columns.append("dominant_tissue")
        score_label = SCORE_LABELS[selection] if not baseline else None
        shown = filtered[columns].style.format({"selection_score": lambda value: decimal(value, 6)} if not baseline else {})
        st.dataframe(
            shown,
            width="stretch",
            hide_index=True,
            height=360,
            column_config={
                "selection_rank": st.column_config.NumberColumn("Peringkat", format="%d", width="small"),
                "gene": st.column_config.TextColumn("ID gen Ensembl", width="large"),
                "selection_score": st.column_config.NumberColumn(score_label, width="small"),
                "dominant_tissue": st.column_config.TextColumn("Kelas dominan (koefisien)", width="large"),
            },
        )
        export = filtered.assign(panel_source="cv_training" if fit is not None else "final_development")
        filename = (
            f"gene_panel_{fit['configuration_id']}_fold_{int(fit['fold'])}.csv"
            if fit is not None
            else f"gene_panel_final_{selector}_{len(genes)}.csv"
        )
        with download_slot:
            download_button(
                "Unduh CSV",
                data=export.to_csv(index=False).encode("utf-8"),
                file_name=filename,
                mime="text/csv",
                icon=":material/download:",
            )
        if is_l1:
            with st.expander("Detail koefisien L1"):
                st.caption(
                    "Kelas dominan mengikuti koefisien absolut terbesar, bukan TPM tertinggi. Gen tanpa koefisien nonzero tidak diberi kelas dominan."
                )
                st.dataframe(
                    filtered[["gene", "l2_coefficient_norm", "nonzero_class_count"]],
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "gene": "ID gen Ensembl",
                        "l2_coefficient_norm": st.column_config.NumberColumn("Norma L2 koefisien", format="%.6f"),
                        "nonzero_class_count": "Jumlah kelas dengan koefisien nonzero",
                    },
                )
            st.caption(f"{SCORE_LABELS['l1']}: koefisien L1 terbesar lintas kelas setelah standardisasi.")
        elif baseline:
            st.caption("Seluruh kandidat gen pada fold, diurutkan menurut ID gen tanpa peringkat seleksi.")
        elif selector == "anova":
            st.caption("Gen diurutkan menurut statistik F ANOVA pada data training.")
        else:
            st.caption(
                f"Gen diurutkan menurut Mutual Information (n_neighbors = {summary['mi_primary_n_neighbors']}, satuan nat)."
            )
        if filtered.empty:
            st.info("Tidak ada gen yang sesuai dengan filter pada rentang peringkat ini.")

    # Selector diagnostics, or XGBoost performance for the baseline.
    with tabs[1]:
        if not baseline:
            render_selector_metrics(tables, selector, genes, fit)
        if fit is not None:
            if not baseline:
                st.divider()
            st.subheader(f"XGBoost - data validation fold {int(fit['fold'])}")
            for column, (label, field) in zip(
                st.columns(3),
                [
                    ("Macro-F1 validasi", "macro_f1"),
                    ("Macro-precision validasi", "macro_precision"),
                    ("Macro-recall validasi", "macro_recall"),
                ],
            ):
                column.metric(label, percent(fit[field]))
        if not baseline:
            render_diagnostic_details(tables, selector, filtered, fit)

    # Stability across folds, shown only for a CV panel with feature selection.
    if len(tabs) == 3:
        with tabs[2]:
            render_stability_details(tables, selector, fit)
