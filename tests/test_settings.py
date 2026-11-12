import contextlib
import io
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from config.settings import REPO_ROOT, Settings, SettingsError, load_settings, main


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.env = {
            "OLLAMA_URL": "http://localhost:11434",
            "JUDGE_URL": "http://localhost:8000",
            "JUDGE_API_KEY": "test-only-key",
            "OPENR1_ROOT": "./data/openr1",
        }

    def test_defaults(self):
        settings = load_settings(self.env)
        self.assertEqual(settings.ollama_model, "gemma4:31b-cloud")
        self.assertEqual(settings.ollama_api_style, "ollama")
        self.assertEqual(settings.openr1_root, (REPO_ROOT / "data/openr1").resolve())
        self.assertEqual(settings.ollama_url, self.env["OLLAMA_URL"])
        self.assertEqual(settings.judge_url, self.env["JUDGE_URL"])
        self.assertEqual(settings.judge_api_key, self.env["JUDGE_API_KEY"])

    def test_explicit_model_and_styles(self):
        for style in ("ollama", "openai"):
            with self.subTest(style=style):
                settings = Settings.from_env(
                    {
                        **self.env,
                        "OLLAMA_MODEL": "another-model",
                        "OLLAMA_API_STYLE": style,
                    }
                )
                self.assertEqual(settings.ollama_model, "another-model")
                self.assertEqual(settings.ollama_api_style, style)

    def test_relative_dataset_root_does_not_depend_on_cwd(self):
        with patch("os.getcwd", return_value=str(REPO_ROOT.parent)):
            self.assertEqual(
                load_settings(self.env).openr1_root,
                (REPO_ROOT / "data/openr1").resolve(),
            )

    def test_absolute_dataset_root_is_preserved(self):
        target = (REPO_ROOT.parent / "datasets").resolve()
        self.assertEqual(
            load_settings({**self.env, "OPENR1_ROOT": str(target)}).openr1_root, target
        )

    def test_each_required_variable_missing_or_blank(self):
        for name in self.env:
            for value in (None, "", "  \t"):
                with self.subTest(name=name, value=value):
                    env = dict(self.env)
                    if value is None:
                        del env[name]
                    else:
                        env[name] = value
                    with self.assertRaisesRegex(SettingsError, name):
                        load_settings(env)

    def test_all_missing_variables_are_reported(self):
        with self.assertRaises(SettingsError) as caught:
            load_settings({})
        for name in self.env:
            self.assertIn(name, str(caught.exception))

    def test_invalid_api_style(self):
        for style in ("", "OPENAI", "other"):
            with self.subTest(style=style):
                with self.assertRaisesRegex(SettingsError, "OLLAMA_API_STYLE"):
                    load_settings({**self.env, "OLLAMA_API_STYLE": style})

    def test_blank_model_is_rejected(self):
        with self.assertRaisesRegex(SettingsError, "OLLAMA_MODEL"):
            load_settings({**self.env, "OLLAMA_MODEL": " "})

    def test_reads_current_environment_each_time(self):
        with patch.dict(os.environ, self.env, clear=True):
            self.assertEqual(load_settings().ollama_model, "gemma4:31b-cloud")
            os.environ["OLLAMA_MODEL"] = "changed"
            self.assertEqual(load_settings().ollama_model, "changed")

    def test_explicit_mapping_is_not_merged_with_environment(self):
        with patch.dict(os.environ, self.env, clear=True):
            with self.assertRaises(SettingsError):
                load_settings({})

    def test_secret_not_in_repr_or_cli_output(self):
        self.assertNotIn(self.env["JUDGE_API_KEY"], repr(load_settings(self.env)))
        output = io.StringIO()
        with patch.dict(os.environ, self.env, clear=True):
            with contextlib.redirect_stdout(output):
                self.assertEqual(main(), 0)
        self.assertNotIn(self.env["JUDGE_API_KEY"], output.getvalue())

    def test_cli_configuration_error(self):
        output = io.StringIO()
        with patch.dict(os.environ, {}, clear=True):
            with contextlib.redirect_stderr(output):
                self.assertEqual(main(), 2)
        self.assertIn("Configuration error:", output.getvalue())
        self.assertIn("JUDGE_API_KEY", output.getvalue())


if __name__ == "__main__":
    unittest.main()
