"""Synthetic byte-level BPE tests for the MiniCPM5 pre-tokenization rule."""
import unittest
from strata_tokenizer import Tokenizer, BYTE_TO_UNICODE, pre_tokenizer_kind

class MiniCPM5TokenizerTest(unittest.TestCase):
    def test_digits_and_specials(self):
        tokens=list(BYTE_TO_UNICODE.values())+['12','123','45','456','123456','<BOS>','<EOS>']
        merges=['1 2','12 3','4 5','45 6','123 456']
        types=[1]*(len(tokens)-2)+[3,3]
        tk=Tokenizer(tokens,merges,types,'minicpm5',{'tokenizer.ggml.bos_token_id':len(tokens)-2,'tokenizer.ggml.eos_token_id':len(tokens)-1})
        self.assertEqual(pre_tokenizer_kind('minicpm5'),'minicpm5')
        self.assertEqual(tk.encode('123456'),[tk.ids['123'],tk.ids['456']])
        self.assertEqual(tk.encode('<BOS>',parse_special=True),[tk.special_ids['bos']])
        self.assertEqual(tk.special_ids['eos'],tk.ids['<EOS>'])
        for text in ('Hallo, Welt! 1234567','def f(x):\n\treturn x + 1234','中文','e\u0301','  \r\n'):
            self.assertEqual(tk.decode(tk.encode(text)),text)

    def test_ignore_merges_and_turn_end(self):
        tokens=list(BYTE_TO_UNICODE.values())+['abc','</s>','<|im_end|>']
        tk=Tokenizer(tokens,[],[1]*(len(tokens)-2)+[3,3],'minicpm5',{'tokenizer.ggml.eos_token_id':len(tokens)-2})
        self.assertTrue(tk.ignore_merges)
        self.assertEqual(tk.encode('abc'),[tk.ids['abc']])
        self.assertEqual(tk.encode('<|im_end|>',parse_special=True),[tk.ids['<|im_end|>']])
        self.assertEqual(tk.special_ids['eos'],tk.ids['</s>'])

if __name__=='__main__':unittest.main()
