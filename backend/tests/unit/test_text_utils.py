from jivaka.ingestion.text_utils import display_filename


def test_display_filename_strips_upload_prefix():
    assert display_filename("f80e0b2664ba474da25043b779e3d04c_Exec-Summary.pdf") == "Exec-Summary.pdf"


def test_display_filename_keeps_name_without_prefix():
    assert display_filename("plain_report.pdf") == "plain_report.pdf"


def test_display_filename_only_strips_one_leading_prefix():
    stored = "a" * 32 + "_" + "b" * 32 + "_x.pdf"
    assert display_filename(stored) == "b" * 32 + "_x.pdf"
