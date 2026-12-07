import importlib
import pkgutil
import unittest

import rfscout


class TestImports(unittest.TestCase):
    def test_every_module_imports(self):
        # Modules used only by live commands (survey, verify, watch) are not loaded by the other tests,
        # so a syntax error there would otherwise go unnoticed.
        for mod in pkgutil.iter_modules(rfscout.__path__):
            if mod.name == '__main__':   # runs the CLI
                continue
            with self.subTest(module=mod.name):
                importlib.import_module(f'rfscout.{mod.name}')
