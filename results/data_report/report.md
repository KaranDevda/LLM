# Dataset report

## Counts per intent and split
| intent | train | valid | test |
|---|---|---|---|
| order_status | 59 | 8 | 14 |
| cancel_order | 57 | 8 | 15 |
| refund_status | 49 | 7 | 15 |
| return_request | 26 | 4 | 14 |
| payment_issue | 20 | 3 | 14 |
| complaint | 30 | 4 | 14 |
| talk_to_human | 26 | 4 | 13 |
| update_details | 15 | 2 | 13 |
| product_query | 14 | 2 | 13 |
| callback_request | 15 | 2 | 13 |
| greeting_smalltalk | 13 | 2 | 13 |
| out_of_scope | 14 | 2 | 13 |

## Counts per language and split
| language | train | valid | test |
|---|---|---|---|
| hinglish | 172 | 27 | 69 |
| hindi | 64 | 8 | 48 |
| english | 102 | 13 | 47 |

| language (% of split) | train | valid | test |
|---|---|---|---|
| hinglish | 50.9 | 56.2 | 42.1 |
| hindi | 18.9 | 16.7 | 29.3 |
| english | 30.2 | 27.1 | 28.7 |

## Sources
```
{
  "train": {
    "synthetic": 165,
    "seed": 173
  },
  "valid": {
    "synthetic": 23,
    "seed": 25
  },
  "test": {
    "handwritten": 44,
    "synthetic_verified": 120
  }
}
```

## Label check (Haiku blind re-label)
```
{
  "checked": 283,
  "disagreements": 119,
  "disagreement_rate": 0.4205,
  "unlabelled": 24,
  "checker_model": "mlx-community/Qwen2.5-7B-Instruct-4bit",
  "note": "label-check disagreements are model-vs-model; auto-dropped unless a human filled the CSV",
  "review_outcome": {
    "keep": 0,
    "fix": 0,
    "drop": 119
  }
}
```

## Leak check / cleaning
```
{
  "before": 392,
  "after_dedupe": 391,
  "dedupe_dropped": {
    "exact_duplicate": 1
  },
  "leak_removed": 5,
  "leak_check_clean": true,
  "per_intent": {
    "order_status": 67,
    "cancel_order": 65,
    "refund_status": 56,
    "return_request": 30,
    "payment_issue": 23,
    "complaint": 34,
    "talk_to_human": 30,
    "update_details": 17,
    "product_query": 16,
    "callback_request": 17,
    "greeting_smalltalk": 15,
    "out_of_scope": 16
  },
  "intents_below_min_for_train": {
    "order_status": 67,
    "cancel_order": 65,
    "refund_status": 56,
    "return_request": 30,
    "payment_issue": 23,
    "complaint": 34,
    "talk_to_human": 30,
    "update_details": 17,
    "product_query": 16,
    "callback_request": 17,
    "greeting_smalltalk": 15,
    "out_of_scope": 16
  }
}
```

## 10 random examples: train

- `refund_status` (hinglish): arre refund kab tak milega
- `cancel_order` (hindi): आप आपने गलती से ऑर्डर किए फिर से ORD 4410 कैसी कर
- `cancel_order` (english): i placed the order by mistake please cancel order OD 3301
- `product_query` (hindi): क्या ये मिक्सर वारंटी के साथ आता है
- `complaint` (hinglish): delivery boy ne bahut badtameezi ki
- `cancel_order` (english): mujhe ye order cancel karna hai OD 45821
- `greeting_smalltalk` (english): ok thank you
- `callback_request` (hindi): मुझे शाम को फोन कर लीजिए अभी बात नहीं कर सकता
- `update_details` (hinglish): naam galat likha gaya hai theek karo
- `callback_request` (hinglish): abhi busy hu kal shaam ko call back karo

## 10 random examples: valid

- `refund_status` (hindi): कल आएगा आपका रिफंड
- `refund_status` (hinglish): return kiye 10 din ho gaye refund nahi aaya
- `order_status` (hinglish): mujye order 45821 tak aane laa 2 hbe
- `cancel_order` (hinglish): kisi ka order cancel karna hai
- `return_request` (hinglish): bhau bhaiya wo phone kharab hai wapas karna hai
- `talk_to_human` (hindi): मैं तुम्हारी ऑर्डर खुदरा होने का एपीआई जरुर करना है, मुझे किसी एजेंट से बात करनी है
- `cancel_order` (hinglish): mujhki ordr cancel karna hai
- `product_query` (english): what is the warranty on this laptop
- `order_status` (hinglish): mujhe ye order OD 7731 kab tak pahunchega
- `greeting_smalltalk` (hindi): हेलो कैसे हो

## 10 random examples: test

- `out_of_scope` (hinglish): bijli ka bill bharna hai
- `greeting_smalltalk` (hinglish): hello kaun bol raha hai
- `return_request` (english): how do i return order OD 6603 the item is damaged
- `talk_to_human` (hinglish): mujhe kisi se baat karni hai agent ko do
- `payment_issue` (hinglish): card se 1500 kat gaye par order place nahi hua
- `payment_issue` (hinglish): paisa kat gaya par order confirm nahi hua
- `update_details` (hinglish): order 58234 ka address badalna hai naya pata bhejta hu
- `callback_request` (hinglish): monday ko call karna
- `payment_issue` (hinglish): upi se payment kiya paisa gaya order nahi dikha
- `talk_to_human` (hindi): एजेंट को फोन दो मुझे आदमी से बात करनी है
