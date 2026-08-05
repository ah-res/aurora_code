from py_scripts.main_total import copy_nqs_training_pdfs


def test_copy_nqs_training_pdfs_places_plots_in_result_directory(tmp_path):
    data_name = "H2_1_sto3g_2_2_pyscf"
    run_tag = "sto3g_2_2"
    nqs_dir = tmp_path / "data" / data_name
    result_dir = tmp_path / "result" / data_name / "main_total"
    elph_pdf = tmp_path / "molecules" / data_name / f"{data_name}_elph_NQS_qphonon_vmc_training_curve.pdf"
    electronic_pdf = nqs_dir / f"training_{run_tag}_NQS.pdf"
    electronic_pdf.parent.mkdir(parents=True)
    elph_pdf.parent.mkdir(parents=True)
    electronic_pdf.write_bytes(b"%PDF electronic")
    elph_pdf.write_bytes(b"%PDF elph")

    copied = copy_nqs_training_pdfs(
        result_dir,
        data_name,
        run_tag,
        nqs_dir,
        {"MKCT-NQS-ELPH": {"elph_nqs_training_curve_pdf": str(elph_pdf)}},
    )

    assert result_dir / f"{data_name}_training_electronic_NQS.pdf" in copied
    assert result_dir / f"{data_name}_training_MKCT_NQS_ELPH.pdf" in copied
    assert (result_dir / f"{data_name}_training_electronic_NQS.pdf").read_bytes() == b"%PDF electronic"
    assert (result_dir / f"{data_name}_training_MKCT_NQS_ELPH.pdf").read_bytes() == b"%PDF elph"
