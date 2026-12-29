Last updated: 2026-12-05

# مكتبة local_attention للغة APL

مكتبة local_attention للغة APL. كلمات عربية للغة APL تلف حزمة Python الحقيقية `local_attention`.

## التثبيت

```
عمار مكتبة تحميل local_attention
```

أو من داخل مشروعك:

```apl
استورد local_attention
```

## الاستخدام

المكتبة بتلف حزمة Python اسمها `local_attention`، فلازم تكون متسطبة:

```
pip install local-attention
```

## الكلمات اللي بتضيفها

**31 عنصراً عربياً** (الدوال: 30، الثوابت: 1).

| الكلمة | تقابل في Python | النوع |
|---|---|---|
| `لوكال_اتينتيون_ترانسفورمير_GEGLU` | `local_attention.transformer.GEGLU` | دالة |
| `لوكال_اتينتيون_ترانسفورمير_GEGLU_فوروارد` | `local_attention.transformer.GEGLU.forward` | دالة |
| `لوكال_اتينتيون_ترانسفورمير_افتراضي` | `local_attention.transformer.default` | دالة |
| `لوكال_اتينتيون_ترانسفورمير_توب_ك` | `local_attention.transformer.top_k` | دالة |
| `لوكال_اتينتيون_ترانسفورمير_ديناميك_بوسيتيون_انحياز` | `local_attention.transformer.DynamicPositionBias` | دالة |
| `لوكال_اتينتيون_ترانسفورمير_ديناميك_بوسيتيون_انحياز_فوروارد` | `local_attention.transformer.DynamicPositionBias.forward` | دالة |
| `لوكال_اتينتيون_ترانسفورمير_ذاكرة_مؤقتة` | `local_attention.transformer.Cache` | دالة |
| `لوكال_اتينتيون_ترانسفورمير_فيد_فوروارد` | `local_attention.transformer.FeedForward` | دالة |
| `لوكال_اتينتيون_ترانسفورمير_ل_2_نورم` | `local_attention.transformer.l2norm` | دالة |
| `لوكال_اتينتيون_ترانسفورمير_لوكال_MHA` | `local_attention.transformer.LocalMHA` | دالة |
| `لوكال_اتينتيون_ترانسفورمير_لوكال_MHA_فوروارد` | `local_attention.transformer.LocalMHA.forward` | دالة |
| `لوكال_اتينتيون_ترانسفورمير_لوكال_ترانسفورمير` | `local_attention.transformer.LocalTransformer` | دالة |
| `لوكال_اتينتيون_ترانسفورمير_لوكال_ترانسفورمير_جينيرات` | `local_attention.transformer.LocalTransformer.generate` | دالة |
| `لوكال_اتينتيون_ترانسفورمير_لوكال_ترانسفورمير_فوروارد` | `local_attention.transformer.LocalTransformer.forward` | دالة |
| `لوكال_اتينتيون_ترانسفورمير_يفال_مزخرف` | `local_attention.transformer.eval_decorator` | دالة |
| `لوكال_اتينتيون_ترانسفورمير_يكسيستس` | `local_attention.transformer.exists` | دالة |
| `لوكال_اتينتيون_روتاري_ابلي_روتاري_بوس_يمب` | `local_attention.rotary.apply_rotary_pos_emb` | دالة |
| `لوكال_اتينتيون_روتاري_دوّر_هالف` | `local_attention.rotary.rotate_half` | دالة |
| `لوكال_اتينتيون_روتاري_سينوسويدال_يمبيدينجس` | `local_attention.rotary.SinusoidalEmbeddings` | دالة |
| `لوكال_اتينتيون_روتاري_سينوسويدال_يمبيدينجس_فوروارد` | `local_attention.rotary.SinusoidalEmbeddings.forward` | دالة |
| `لوكال_اتينتيون_روتاري_يكسيستس` | `local_attention.rotary.exists` | دالة |
| `لوكال_اتينتيون_لوكال_اتينتيون_أقصى_نيج_قيمة` | `local_attention.local_attention.max_neg_value` | دالة |
| `لوكال_اتينتيون_لوكال_اتينتيون_إلى` | `local_attention.local_attention.to` | دالة |
| `لوكال_اتينتيون_لوكال_اتينتيون_افتراضي` | `local_attention.local_attention.default` | دالة |
| `لوكال_اتينتيون_لوكال_اتينتيون_حشو_إلى_مولتيبل` | `local_attention.local_attention.pad_to_multiple` | دالة |
| `لوكال_اتينتيون_لوكال_اتينتيون_ل_2_نورم` | `local_attention.local_attention.l2norm` | دالة |
| `لوكال_اتينتيون_لوكال_اتينتيون_لوك_اراوند` | `local_attention.local_attention.look_around` | دالة |
| `لوكال_اتينتيون_لوكال_اتينتيون_لوكال_اتينتيون` | `local_attention.local_attention.LocalAttention` | دالة |
| `لوكال_اتينتيون_لوكال_اتينتيون_لوكال_اتينتيون_فوروارد` | `local_attention.local_attention.LocalAttention.forward` | دالة |
| `لوكال_اتينتيون_لوكال_اتينتيون_يكسيستس` | `local_attention.local_attention.exists` | دالة |
| `لوكال_اتينتيون_لوكال_اتينتيون_TOKEN_SELF_ATTN_VALUE` | `local_attention.local_attention.TOKEN_SELF_ATTN_VALUE` | ثابت |
