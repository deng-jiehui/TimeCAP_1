import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import value_pairupdate as update
import value_pairresume as resume


class Resume(unittest.TestCase):
    def test_strict_pre_and_post_repair(self):
        self.assertEqual(update.WORDS.name,'words.json')
        src=Path(update.__file__)
        self.assertEqual(resume.sha(src),resume.REPAIR)
        with tempfile.TemporaryDirectory()as folder:
            item=Path(folder)/'feedback.json'
            self.assertEqual(resume.original(src,item),resume.REPAIR)
            for old in (resume.PRIOR,resume.REPAIR):
                item.write_text('{"spec":{"source":"'+old+'"}}')
                self.assertEqual(resume.original(src,item),old)
                other=item.with_name('test.py')
                other.write_text(src.read_text()+'\n')
                with self.assertRaises(ValueError):resume.original(other,item)
            item.write_text('{"spec":{"source":"older"}}')
            with self.assertRaises(ValueError):resume.original(src,item)

    def test_new_rewrites_always_log_repaired_source(self):
        with patch.object(update,'config',return_value=dict(source=resume.PRIOR)),\
             patch.object(update,'sha',return_value=resume.REPAIR),\
             patch.object(update,'prompts',return_value={}),patch.object(update,'rephrase',return_value={}):
            self.assertNotIn('rewrite',update.settings(update.UPDATED))
            x=update.settings(update.CUE)
            self.assertEqual(x['rewrite'],resume.REPAIR)
            self.assertEqual(x['source'],resume.PRIOR)


if __name__=='__main__':unittest.main()
