import unittest
from unittest.mock import patch

from research.validate_aug import validate


class AugValidation(unittest.TestCase):
    def test_a1_uses_assigned_edit_band_and_rejects_copies(self):
        text = "The quick brown fox jumped across the narrow stream, leaving tracks in the mud near the old bridge. " * 2
        parent = dict(id="p/0", parent_group_id="p", label=0, lang="en", text=text, edit_band="ultra_light")
        edit = {"id": "p/0", "parent_group_id": "p", "text": text.replace("narrow", "shallow", 1)}
        report = validate("validate-a1", [parent], [edit])
        self.assertTrue(report["ok"])
        self.assertAlmostEqual(report["rows"][0]["metrics"]["edit_distance"], .007112663647121931)
        for band, distance, ok in (("ultra_light", 0., False), ("ultra_light", .01, True),
                                   ("light", .01, False), ("light", .02447, True), ("light", .024471, False)):
            with self.subTest(band=band, distance=distance), patch("research.validate_aug.extent", return_value=distance):
                self.assertEqual(validate("validate-a1", [dict(parent, edit_band=band)], [edit])["ok"], ok)
        for copy, error in ((text, "exact_copy"), ("• " + text.upper().replace(",", ""), "format_only_copy")):
            report = validate("validate-a1", [parent], [dict(edit, text=copy)])
            self.assertIn(error, report["error_counts"])

    def test_a1_rejects_invisible_character_only_changes(self):
        text = "We walked from the Cafe\u0301 across the narrow stream toward the old stone bridge. " * 2
        parent = dict(id="p/0", parent_group_id="p", label=0, lang="en", text=text, edit_band="ultra_light")
        for mark in ("\u200d", "\ufe0f", "\u034f", "\U000e0100"):
            with self.subTest(mark=ascii(mark)):
                edit = dict(id="p/0", parent_group_id="p", text=text.replace("e\u0301", f"e{mark}\u0301", 1))
                report = validate("validate-a1", [parent], [edit])
                self.assertEqual(report["rows"][0]["errors"], ["format_only_copy"])

        edit = dict(id="p/0", parent_group_id="p", text=text.replace("e\u0301", "e", 1))
        self.assertTrue(validate("validate-a1", [parent], [edit])["ok"])

    def test_trans_checks_both_scripts_and_rejects_bad_provenance(self):
        sources = [dict(id=f"p/{i}", parent_group_id="p", label=i, lang="en",
                        text=f"We walked by the old river across the town on day {i}.") for i in range(3)]
        for lang, translation in (("es", "Caminamos junto al río viejo cruzando el pueblo el día"),
                                  ("ru", "В этот день мы гуляли у старой реки через весь город")):
            generated = [dict(id=f"p/{i}", parent_group_id="p", text=f"{translation} {i}.") for i in range(3)]
            with self.subTest(lang=lang):
                self.assertTrue(validate("validate-trans", sources, generated, lang)["ok"])
        generated[0].update(parent_group_id="wrong", text="Translation: I walked to the river.")
        generated[1].update(id="p/0", text="I’m sorry, but I cannot translate that.")
        generated[2].update(text="Да")
        report = validate("validate-trans", sources, generated, "ru")
        self.assertFalse(report["ok"])
        self.assertEqual(report["missing_ids"], ["p/1"])
        self.assertEqual(report["error_counts"], dict(duplicate_id=2, parent_group_id_mismatch=1, prompt_wrapper=1,
                                                      refusal=1, wrong_script=2, length_ratio_out_of_band=1,
                                                      missing_id=1))

    def test_trans_rejects_russian_and_spanish_polite_wrappers(self):
        sources = [dict(id=f"p/{i}", parent_group_id="p", label=i, lang="en",
                        text=f"We walked by the old river across the town on day {i}.") for i in range(3)]
        for lang, prefix, translation in (
            ("ru", "Вот перевод:", "В этот день мы гуляли у старой реки через весь город"),
            ("ru", "Конечно, вот перевод:", "В этот день мы гуляли у старой реки через весь город"),
            ("es", "Claro, aquí tienes la traducción:", "Caminamos junto al río viejo cruzando el pueblo el día"),
        ):
            generated = [dict(id=f"p/{i}", parent_group_id="p", text=f"{translation} {i}.") for i in range(3)]
            generated[0]["text"] = f"{prefix} {generated[0]['text']}"
            with self.subTest(prefix=prefix):
                report = validate("validate-trans", sources, generated, lang)
                self.assertEqual(report["error_counts"], {"prompt_wrapper": 1})
                self.assertEqual(report["rows"][0]["errors"], ["prompt_wrapper"])
