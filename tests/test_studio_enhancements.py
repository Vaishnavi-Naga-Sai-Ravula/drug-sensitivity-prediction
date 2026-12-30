import tempfile
import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest

from pathdsp.auth_store import (
    PRIMARY_ROLES,
    authenticate_user,
    clear_user_history,
    create_account,
    db_health_status,
    delete_analysis_record,
    is_valid_email,
    is_valid_member_id,
    list_analysis_history,
    save_analysis_record,
    user_history_summary,
    validate_passkey,
)
from pathdsp.oncology_3d import benchmark_progression_chart, screening_landscape_3d
from pathdsp.pair_report import build_pair_pdf_report, mc_stability_label
from pathdsp.screening_ui import _build_wetlab_brief_md, screen_cell_line_drugs

ROOT = Path(__file__).resolve().parents[1]


class StudioEnhancementTests(unittest.TestCase):
    def test_intro_portal_resets_viewport_and_prevents_remount(self):
        portal_js = (ROOT / "ui/intro/portal.js").read_text(encoding="utf-8")
        portal_css = (ROOT / "ui/intro/portal.css").read_text(encoding="utf-8")
        self.assertIn("syncWorkspaceViewport", portal_js)
        self.assertIn("__pathdspFinishedGen", portal_js)
        self.assertIn("dispatchEvent(new Event('resize'))", portal_js)
        self.assertIn(".st-key-cinematic_portal", portal_css)

    def test_studio_html_has_six_3d_scenes_and_dual_themes(self):
        studio = (ROOT / "ui/studio.html").read_text(encoding="utf-8")
        for scene in ("dna", "molecule", "cell", "atlas", "pathway", "surface"):
            self.assertIn(f'data-scene="{scene}"', studio)
        self.assertIn("body.light", studio)
        self.assertIn("prefers-reduced-motion", studio)

    def test_sqlite_auth_and_persistent_history_lifecycle(self):
        # Universal email & Member ID validation
        for addr in ("ananya@gmail.com", "student@iitb.ac.in", "faculty@university.edu.in", "user@nic.in", "analyst@nih.gov"):
            self.assertTrue(is_valid_email(addr), addr)
        self.assertFalse(is_valid_email("not-an-email"))
        self.assertTrue(is_valid_member_id("BV-1001"))
        self.assertFalse(is_valid_member_id("bad id"))

        # Strict passkey rules: >=6 chars, 1 upper, 1 lower, 1 digit, 1 symbol
        self.assertEqual(validate_passkey("Ab1@xy"), [])
        self.assertTrue(validate_passkey("Ab1@x"))        # too short
        self.assertTrue(validate_passkey("ab1@xyz"))      # missing uppercase
        self.assertTrue(validate_passkey("AB1@XYZ"))      # missing lowercase
        self.assertTrue(validate_passkey("Abc@xyz"))      # missing digit
        self.assertTrue(validate_passkey("Abc123"))       # missing symbol

        self.assertEqual(
            list(PRIMARY_ROLES),
            [
                "Oncology Researcher",
                "Clinician / Reference User",
                "Bioinformatics Scientist",
                "Data Scientist / ML Engineer",
                "Student / Research Scholar",
                "Reviewer / Evaluator",
                "General User / Other",
            ],
        )

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test_biovyra.db"
            health = db_health_status(db)
            self.assertTrue(health["connected"])
            with self.assertRaises(ValueError):
                create_account("Ananya Rao", "ananya@gmail.com", "weak123", "Oncology Researcher", db_path=db)

            created = create_account("Ananya Rao", "ananya.rao@university.edu.in", "Secure@2026", "Oncology Researcher", db_path=db)
            self.assertEqual(created["email"], "ananya.rao@university.edu.in")
            self.assertTrue(created["member_id"].startswith("BV-"))
            with self.assertRaises(ValueError):
                create_account("Duplicate", "ananya.rao@university.edu.in", "Secure@2026", db_path=db)
            with self.assertRaises(ValueError):
                authenticate_user("ananya.rao@university.edu.in", "Wrong@2026", db_path=db)
            authed = authenticate_user("ANANYA.RAO@UNIVERSITY.EDU.IN", "Secure@2026", db_path=db)
            self.assertEqual(authed["full_name"], "Ananya Rao")
            # Member ID sign-in (case-insensitive)
            authed_by_id = authenticate_user(created["member_id"].lower(), "Secure@2026", db_path=db)
            self.assertEqual(authed_by_id["email"], "ananya.rao@university.edu.in")

            rid1 = save_analysis_record(
                authed["email"],
                "Prediction",
                "ABT737 × SIDM000042",
                dataset="GDSC",
                key_score=-0.616,
                predicted_ic50_uM=4.13,
                uncertainty_interval="[-0.920, -0.312]",
                mc_stability="Moderately Stable",
                sensitivity_band="Intermediate",
                db_path=db,
            )
            save_analysis_record(
                authed["email"],
                "Drug Ranking",
                "SIDM000042 (144 drugs)",
                dataset="GDSC",
                key_score=1.42,
                sensitivity_band="Sensitive",
                db_path=db,
            )
            summary = user_history_summary(authed["email"], db_path=db)
            self.assertEqual(summary["total_saved"], 2)
            self.assertEqual(summary["single_predictions"], 1)
            self.assertEqual(summary["rankings"], 1)
            self.assertEqual(len(list_analysis_history(authed["email"], category="Predictions", db_path=db)), 1)
            self.assertEqual(len(list_analysis_history(authed["email"], category="Rankings", db_path=db)), 1)

            delete_analysis_record(authed["email"], rid1, db_path=db)
            self.assertEqual(len(list_analysis_history(authed["email"], category="All", db_path=db)), 1)
            clear_user_history(authed["email"], db_path=db)
            self.assertEqual(len(list_analysis_history(authed["email"], category="All", db_path=db)), 0)

    def test_biovyra_auth_portal_copy_tabs_and_guest_flow(self):
        auth_src = (ROOT / "pathdsp/auth_ui.py").read_text(encoding="utf-8")
        for forbidden in ("dr.ananya@biovyra.lab", "@oncologylab.in", ".org", "researcher@institute.org"):
            self.assertNotIn(forbidden, auth_src)
        for required in (
            "<h2>Biovyra</h2>",
            "Email or Member ID",
            "Enter registered email or Member ID",
            "Access Passkey",
            "Enter your passkey",
            "Don't have member access yet? Register Lab Profile",
            "If you have not registered your profile yet, register below to get member access.",
            "Member Name",
            "Ananya Rao",
            "Email (Personal, Academic, or Lab)",
            "name@gmail.com / name@university.edu.in",
            "Create Passkey",
            "Min. 6 chars (A-Z, a-z, 0-9 & symbol)",
            "Confirm Passkey",
            "Re-enter your passkey",
            "Register & Continue",
            "Already have member access? Sign In",
            "Explore as Guest (Instant Demo)",
        ):
            self.assertIn(required, auth_src)

        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
        app.session_state["intro_finished"] = True
        app.session_state["require_login_portal"] = True
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["auth_active_tab"], "signin")

        # Click bottom helper link to switch to Register Lab Profile tab
        to_signup = next(b for b in app.button if b.key == "auth_switch_to_signup")
        to_signup.click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["auth_active_tab"], "signup")

        # Click bottom helper link to switch back to Member Access tab
        to_signin = next(b for b in app.button if b.key == "auth_switch_to_signin")
        to_signin.click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["auth_active_tab"], "signin")

        # Instant Guest Demo continues straight into workspace
        guest_btn = next(b for b in app.button if b.key == "auth_guest_continue")
        guest_btn.click().run()
        self.assertFalse(app.exception)
        self.assertIn("auth_user", app.session_state)
        self.assertFalse(app.session_state["require_login_portal"])

    def test_single_pair_pdf_report_and_mc_stability_tiers(self):
        self.assertEqual(mc_stability_label(0.11)[0], "Stable")
        self.assertEqual(mc_stability_label(0.17)[0], "Moderately Stable")
        self.assertEqual(mc_stability_label(0.25)[0], "Variable")
        pdf_bytes = build_pair_pdf_report(
            drug="ABT737",
            cell="SIDM000042",
            source="GDSC",
            predicted=-0.6162,
            actual=-0.7547,
            zscore_summary={
                "predicted_ic50_zscore": 0.12,
                "reference_q25_neglog10_ic50": -1.415,
                "reference_q75_neglog10_ic50": -0.199,
                "predicted_reference_quartile": "Intermediate (Q25–Q75)",
            },
            cell_meta={"cell_line_name": "PL4", "cancer_type": "Pancreatic Carcinoma", "cancer_subtype": "Pancreas"},
            mc_summary={"mean": -0.6162, "sd": 0.1553, "normal_low": -0.9205, "normal_high": -0.3118, "passes": 30},
            group_values={"CHEM": 0.14, "DG-Net": -0.05, "EXP": 0.08, "MUT-Net": 0.04, "CNV-Net": -0.02},
            model_sha256="abc123def456",
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertGreater(len(pdf_bytes), 2500)

    def test_wetlab_screening_and_3d_landscape_light_and_dark(self):
        source, frame, latency_ms = screen_cell_line_drugs("SIDM00003", "GDSC")
        self.assertEqual(source, "GDSC")
        self.assertGreaterEqual(len(frame), 100)
        self.assertGreater(latency_ms, 0.0)
        self.assertTrue(frame["predicted_neglog10_ic50"].is_monotonic_decreasing)
        self.assertIn("wetlab_priority_tier", frame.columns)

        light_3d = screening_landscape_3d(frame, "SIDM00003", dark=False)
        dark_3d = screening_landscape_3d(frame, "SIDM00003", dark=True)
        self.assertNotEqual(light_3d.layout.paper_bgcolor, dark_3d.layout.paper_bgcolor)
        self.assertGreater(len(light_3d.frames), 10)
        self.assertGreater(len(dark_3d.frames), 10)

        brief = _build_wetlab_brief_md("SIDM00003", source, frame, latency_ms)
        self.assertIn("BIOVYRA In Silico Computational Prioritization Brief", brief)
        self.assertIn("not** a clinical treatment recommendation", brief)

        prog_light = benchmark_progression_chart(dark=False)
        prog_dark = benchmark_progression_chart(dark=True)
        self.assertNotEqual(prog_light.layout.paper_bgcolor, prog_dark.layout.paper_bgcolor)

        from pathdsp.interactive import gallery_html
        from pathdsp.oncology_3d import cancer_cohort_3d, top_drugs_diverging_chart
        div_fig = top_drugs_diverging_chart(frame, "SIDM00003", dark=False)
        self.assertGreaterEqual(len(div_fig.data), 1)
        cohort_fig = cancer_cohort_3d(frame.assign(cell="SIDM00003", cancer_type="Skin"), "5-Fluorouracil", dark=True)
        html_3d = gallery_html({"cohort": cohort_fig}, standalone=True, dark=True)
        self.assertIn("data-orbit-3d", html_3d)
        self.assertIn("scene.camera.eye", html_3d)
        auth_src = (ROOT / "pathdsp/auth_ui.py").read_text(encoding="utf-8")
        self.assertNotIn("researcher@institute.org", auth_src)

    def test_q25_q75_gauge_needle_uses_pure_svg_pivot_and_five_paper_methods(self):
        gauge_html = (ROOT / "ui/ic50_gauge.html").read_text(encoding="utf-8")
        self.assertNotIn("needle.style.transformOrigin", gauge_html)
        self.assertIn("drawQ(qTarget)", gauge_html)

        from pathdsp.literature import literature_coverage
        from pathdsp.paper_extensions import (
            compare_ig_vs_shap,
            compare_pathway_scores,
            pathway_mutation_gtest,
            scale_bridge_conversion,
        )
        cov = literature_coverage()
        self.assertEqual(len(cov), 5)
        self.assertIn("Key Limitation in Paper", cov.columns)

        gtest = pathway_mutation_gtest(
            ["EGFR", "ERBB2", "TP53"],
            {"ERBB": {"EGFR", "ERBB2", "GRB2", "AKT1"}, "OTHER": {"AAA", "BBB", "CCC"}},
        )
        self.assertEqual(gtest.iloc[0]["pathway"], "ERBB")
        self.assertLess(gtest.iloc[0]["p_value"], 0.01)

        bridge = scale_bridge_conversion(1.0)
        self.assertAlmostEqual(bridge["ic50_uM"], 0.1, places=6)
        self.assertAlmostEqual(bridge["paso_ln_ic50"], -2.302585, places=4)

        import pandas as pd
        ig_df = pd.DataFrame({"feature": [f"f{i}" for i in range(10)], "integrated_gradients": list(range(10))})
        sh_df = pd.DataFrame({"feature": [f"f{i}" for i in range(10)], "shap_value": [i * 2 for i in range(10)]})
        agree = compare_ig_vs_shap(ig_df, sh_df)
        self.assertAlmostEqual(agree["pearson_r"], 1.0, places=5)
        self.assertEqual(agree["top20_overlap_count"], 10)

        expr = pd.DataFrame({"gene": [f"G{i}" for i in range(20)], "S1": range(20), "S2": range(19, -1, -1)})
        gmt = "P1\tdesc\t" + "\t".join(f"G{i}" for i in range(15, 20))
        pw = compare_pathway_scores(expr.to_csv(index=False).encode(), gmt.encode())
        self.assertIn("pathway_zscore", pw.columns)
        self.assertIn("plage_svd_score", pw.columns)

    def test_app_renders_all_workspaces_in_light_and_dark(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
        app.session_state["intro_finished"] = True
        app.run()
        self.assertFalse(app.exception)
        for theme in ("light", "dark"):
            app.selectbox(key="theme_choice").set_value(theme).run()
            self.assertFalse(app.exception)

        # Visit ALL 7 workspace pages cleanly with zero exceptions
        for section in ("Overview", "Explorer", "Evaluation", "Explainability", "History", "Methods & deploy", "Predict"):
            app.radio[0].set_value(section).run()
            self.assertFalse(app.exception, f"Exception on page {section}: {app.exception}")

        # 1. Click Predict response on GDSC measured pair (exercises live v8 Champion panel, gauges, MC, SHAP, PDF)
        app.selectbox(key="predict_catalogue_drug").set_value("Afatinib")
        app.selectbox(key="predict_catalogue_cell").set_value("SIDM00003")
        predict_submit = next(b for b in app.button if b.label == "Predict response")
        predict_submit.click().run()
        self.assertFalse(app.exception, f"Exception on GDSC measured Predict: {app.exception}")
        self.assertTrue(
            any("Biovyra v8 Offline 5×10-Fold OOF Ensemble" in str(m.value) for m in app.markdown),
            "Expected Biovyra v8 Offline 5×10-Fold OOF Ensemble panel on GDSC measured pair",
        )

        # 2. Click Predict response on CCLE pair (exercises Joint GDSC+CCLE adapted model)
        app.selectbox(key="predict_catalogue_drug").set_value("17-AAG")
        app.selectbox(key="predict_catalogue_cell").set_value("ACH-000001")
        predict_submit = next(b for b in app.button if b.label == "Predict response")
        predict_submit.click().run()
        self.assertFalse(app.exception, f"Exception on CCLE Predict: {app.exception}")
        self.assertTrue(
            any("Biovyra Joint GDSC+CCLE Source-Calibrated Ensemble" in str(m.value) for m in app.markdown),
            "Expected Biovyra Joint GDSC+CCLE Source-Calibrated Ensemble panel on CCLE pair",
        )

        # 3. Click Predict response on novel / unmeasured GDSC×CCLE cross-source pair
        app.selectbox(key="predict_catalogue_drug").set_value("Afatinib")
        app.selectbox(key="predict_catalogue_cell").set_value("ACH-000012")
        predict_submit = next(b for b in app.button if b.label == "Predict response")
        predict_submit.click().run()
        self.assertFalse(app.exception, f"Exception on unmeasured Predict: {app.exception}")
        self.assertTrue(
            any("Biovyra Online 30-Pass MC Ensemble" in str(m.value) for m in app.markdown),
            "Expected Biovyra Online 30-Pass MC Ensemble panel on cross-source novel pair",
        )

        # 4. Run full wet-lab drug screening
        screen_btn = next(b for b in app.button if b.label == "Screen all supported drugs for this cell line")
        screen_btn.click().run()
        self.assertFalse(app.exception)
        self.assertIn("wetlab_screening", app.session_state)

        # 5. Click PASO G-test on Methods & deploy
        app.radio[0].set_value("Methods & deploy").run()
        self.assertFalse(app.exception)
        gtest_btn = next(b for b in app.button if b.key == "run_paso_gtest_btn")
        gtest_btn.click().run()
        self.assertFalse(app.exception)

    def test_cancer_tissue_lineage_and_keyword_filtering_across_studio(self):
        from pathdsp.cell_context import (
            available_cancer_lineages,
            cell_annotation,
            cell_display_label,
            filter_cells_by_cancer,
        )
        from pathdsp.inference import dataset_resource

        all_cells = sorted(set(dataset_resource("GDSC").cell_ids) | set(dataset_resource("CCLE").cell_ids))
        lineages = available_cancer_lineages(all_cells)
        self.assertIn("Skin", lineages)
        self.assertIn("Lung", lineages)
        self.assertIn("Breast", lineages)

        skin_cells = filter_cells_by_cancer(all_cells, lineage="Skin")
        self.assertGreaterEqual(len(skin_cells), 20)
        self.assertIn("SIDM00003", skin_cells)
        self.assertIn("ACH-000014", skin_cells)
        self.assertNotIn("ACH-000012", skin_cells)  # Lung
        for cid in skin_cells:
            self.assertEqual(cell_annotation(cid)["cancer_lineage"], "Skin")

        kw_skin = filter_cells_by_cancer(all_cells, query="skin")
        self.assertIn("SIDM00003", kw_skin)
        self.assertIn("ACH-000014", kw_skin)
        self.assertIn("ACH-000019", filter_cells_by_cancer(all_cells, query="MCF-7"))
        self.assertIn("Skin", cell_display_label("SIDM00003"))

        # End-to-end UI verification in Predict, Cell-Line Ranking, and Explorer
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
        app.session_state["intro_finished"] = True
        app.run()
        app.radio[0].set_value("Predict").run()
        self.assertFalse(app.exception)

        # Typing "skin" filters cell lines to skin cancers
        app.text_input(key="predict_all_cell_search").set_value("skin").run()
        self.assertFalse(app.exception)
        opts_skin = list(app.selectbox(key="predict_catalogue_cell").options)
        self.assertIn("SIDM00003", opts_skin)
        self.assertNotIn("ACH-000012", opts_skin)

        # Reset text search and use the Cancer Tissue / Lineage dropdown
        app.text_input(key="predict_all_cell_search").set_value("").run()
        app.selectbox(key="predict_all_cell_lineage").set_value("Skin").run()
        self.assertFalse(app.exception)
        opts_lin = list(app.selectbox(key="predict_catalogue_cell").options)
        self.assertIn("SIDM00003", opts_lin)
        self.assertTrue(all(cell_annotation(c)["cancer_lineage"] == "Skin" for c in opts_lin))

        # Select Afatinib + SIDM00003 (GDSC), rank all cell lines, and filter ranked cohort to Skin
        app.selectbox(key="predict_catalogue_drug").set_value("Afatinib")
        app.selectbox(key="predict_catalogue_cell").set_value("SIDM00003")
        next(b for b in app.button if b.label == "Predict response").click().run()
        self.assertFalse(app.exception)
        rank_btn = next(b for b in app.button if b.label == "Rank cell lines for selected drug")
        rank_btn.click().run()
        self.assertFalse(app.exception)
        app.selectbox(key="cell_rank_tissue_GDSC").set_value("Skin").run()
        self.assertFalse(app.exception)
        ranked_out = [
            v for v in app.session_state["workspace_outputs"].values()
            if v.get("section") == "cell_ranking"
        ][-1]["tables"]["cell_line_ranking"]
        self.assertGreater(len(ranked_out), 5)
        self.assertTrue(all(str(x) == "Skin" for x in ranked_out["cancer_lineage"]))

        # Verify Explorer Tissue / Lineage & keyword "skin" filter
        app.radio[0].set_value("Explorer").run()
        self.assertFalse(app.exception)
        app.selectbox(key="exp_lineage_filter").set_value("Skin").run()
        self.assertFalse(app.exception)
        app.text_input(key="exp_keyword").set_value("melanoma").run()
        self.assertFalse(app.exception)

    def test_cross_platform_lf_integrity_parity_for_ccle_and_biology(self):
        """Simulate Linux LF git checkout of CCLE & biology text files and ensure SHA-256 verification passes while rejecting tampering."""
        import json
        from pathdsp.biology import _sha256_matches_text_safe
        from pathdsp.inference import candidate_model_resource, verify_artifact_digest

        ccle_dir = ROOT / "artifacts" / "ccle_adapted"
        manifest = json.loads((ccle_dir / "manifest.json").read_text(encoding="utf-8"))
        bio_dir = ROOT / "app_data" / "biology"
        prov = json.loads((bio_dir / "provenance.json").read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1. Verify CCLE text files pass under Linux LF checkout and fail if tampered by 1 byte
            for fname in ("candidate_metadata.json", "candidate_results.json", "ccle_heldout_predictions.csv", "split_membership.csv"):
                lf_copy = tmp_path / fname
                lf_bytes = (ccle_dir / fname).read_bytes().replace(b"\r\n", b"\n")
                lf_copy.write_bytes(lf_bytes)
                self.assertTrue(verify_artifact_digest(lf_copy, manifest[fname]), f"LF parity failed for {fname}")
                tampered = tmp_path / f"bad_{fname}"
                tampered.write_bytes(lf_bytes + b" ")
                self.assertFalse(verify_artifact_digest(tampered, manifest[fname]), f"Tampering not caught for {fname}")

            # 2. Verify biology CSV files pass under Linux LF checkout and fail if tampered
            for src_path, expected in (
                (bio_dir / "cell_model_mapping.csv", prov["packaged_sha256"]["cell_model_mapping.csv"]),
                (ROOT / "app_data" / "drug_gene_evidence.csv", prov["source_sha256"]["drug_gene_evidence.csv"]),
            ):
                lf_copy = tmp_path / src_path.name
                lf_bytes = src_path.read_bytes().replace(b"\r\n", b"\n")
                lf_copy.write_bytes(lf_bytes)
                self.assertTrue(_sha256_matches_text_safe(lf_copy, expected), f"Biology LF parity failed for {src_path.name}")
                tampered = tmp_path / f"bad_{src_path.name}"
                tampered.write_bytes(lf_bytes + b"x")
                self.assertFalse(_sha256_matches_text_safe(tampered, expected))

        # 3. Verify live candidate_model_resource() loads cleanly and Base Paper PDF exists
        model, meta, prep, sha = candidate_model_resource()
        self.assertTrue(meta.get("candidate_only"))
        self.assertTrue((ROOT / "docs" / "papers" / "PathDSP_Base_Paper_Tang_Gottlieb_2021.pdf").is_file())


if __name__ == "__main__":
    unittest.main()
