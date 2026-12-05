"""مولّد تلقائياً — مكتبة local_attention لـ APL.

مكتبة local_attention للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية local_attention، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

LOCAL_ATTENTION_FUNCS = {
    "لوكال_اتينتيون_ترانسفورمير_GEGLU": "local_attention.transformer.GEGLU",
    "لوكال_اتينتيون_ترانسفورمير_GEGLU_فوروارد": "local_attention.transformer.GEGLU.forward",
    "لوكال_اتينتيون_ترانسفورمير_افتراضي": "local_attention.transformer.default",
    "لوكال_اتينتيون_ترانسفورمير_توب_ك": "local_attention.transformer.top_k",
    "لوكال_اتينتيون_ترانسفورمير_ديناميك_بوسيتيون_انحياز": "local_attention.transformer.DynamicPositionBias",
    "لوكال_اتينتيون_ترانسفورمير_ديناميك_بوسيتيون_انحياز_فوروارد": "local_attention.transformer.DynamicPositionBias.forward",
    "لوكال_اتينتيون_ترانسفورمير_ذاكرة_مؤقتة": "local_attention.transformer.Cache",
    "لوكال_اتينتيون_ترانسفورمير_فيد_فوروارد": "local_attention.transformer.FeedForward",
    "لوكال_اتينتيون_ترانسفورمير_ل_2_نورم": "local_attention.transformer.l2norm",
    "لوكال_اتينتيون_ترانسفورمير_لوكال_MHA": "local_attention.transformer.LocalMHA",
    "لوكال_اتينتيون_ترانسفورمير_لوكال_MHA_فوروارد": "local_attention.transformer.LocalMHA.forward",
    "لوكال_اتينتيون_ترانسفورمير_لوكال_ترانسفورمير": "local_attention.transformer.LocalTransformer",
    "لوكال_اتينتيون_ترانسفورمير_لوكال_ترانسفورمير_جينيرات": "local_attention.transformer.LocalTransformer.generate",
    "لوكال_اتينتيون_ترانسفورمير_لوكال_ترانسفورمير_فوروارد": "local_attention.transformer.LocalTransformer.forward",
    "لوكال_اتينتيون_ترانسفورمير_يفال_مزخرف": "local_attention.transformer.eval_decorator",
    "لوكال_اتينتيون_ترانسفورمير_يكسيستس": "local_attention.transformer.exists",
    "لوكال_اتينتيون_روتاري_ابلي_روتاري_بوس_يمب": "local_attention.rotary.apply_rotary_pos_emb",
    "لوكال_اتينتيون_روتاري_دوّر_هالف": "local_attention.rotary.rotate_half",
    "لوكال_اتينتيون_روتاري_سينوسويدال_يمبيدينجس": "local_attention.rotary.SinusoidalEmbeddings",
    "لوكال_اتينتيون_روتاري_سينوسويدال_يمبيدينجس_فوروارد": "local_attention.rotary.SinusoidalEmbeddings.forward",
    "لوكال_اتينتيون_روتاري_يكسيستس": "local_attention.rotary.exists",
    "لوكال_اتينتيون_لوكال_اتينتيون_أقصى_نيج_قيمة": "local_attention.local_attention.max_neg_value",
    "لوكال_اتينتيون_لوكال_اتينتيون_إلى": "local_attention.local_attention.to",
    "لوكال_اتينتيون_لوكال_اتينتيون_افتراضي": "local_attention.local_attention.default",
    "لوكال_اتينتيون_لوكال_اتينتيون_حشو_إلى_مولتيبل": "local_attention.local_attention.pad_to_multiple",
    "لوكال_اتينتيون_لوكال_اتينتيون_ل_2_نورم": "local_attention.local_attention.l2norm",
    "لوكال_اتينتيون_لوكال_اتينتيون_لوك_اراوند": "local_attention.local_attention.look_around",
    "لوكال_اتينتيون_لوكال_اتينتيون_لوكال_اتينتيون": "local_attention.local_attention.LocalAttention",
    "لوكال_اتينتيون_لوكال_اتينتيون_لوكال_اتينتيون_فوروارد": "local_attention.local_attention.LocalAttention.forward",
    "لوكال_اتينتيون_لوكال_اتينتيون_يكسيستس": "local_attention.local_attention.exists",
}

LOCAL_ATTENTION_CONSTS = {
    "لوكال_اتينتيون_لوكال_اتينتيون_TOKEN_SELF_ATTN_VALUE": "local_attention.local_attention.TOKEN_SELF_ATTN_VALUE",
}

IMPORT_MODULES = ['local_attention', 'local_attention.local_attention', 'local_attention.rotary', 'local_attention.transformer']
IMPORT_CHECK = r"(?<![\w.])(?:local_attention)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

LOCAL_ATTENTION_HELP = [
    "# local_attention - مكتبة local_attention للغة APL",
]

_LOCAL_ATTENTION_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _local_attention_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in LOCAL_ATTENTION_CONSTS:
        return LOCAL_ATTENTION_CONSTS[word]
    if word in LOCAL_ATTENTION_FUNCS:
        return LOCAL_ATTENTION_FUNCS[word] + (open_paren or "")
    return match.group(0)


def LOCAL_ATTENTION_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _LOCAL_ATTENTION_TOKEN.sub(_local_attention_replace, text)
