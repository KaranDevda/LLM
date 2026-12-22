# Dataset report

## Counts per intent and split
| intent | train | valid | test |
|---|---|---|---|
| order_status | 59 | 8 | 24 |
| cancel_order | 54 | 7 | 24 |
| refund_status | 46 | 6 | 24 |
| return_request | 24 | 3 | 24 |
| payment_issue | 20 | 3 | 24 |
| complaint | 26 | 4 | 24 |
| talk_to_human | 26 | 4 | 21 |
| update_details | 88 | 12 | 23 |
| product_query | 61 | 8 | 22 |
| callback_request | 79 | 11 | 23 |
| greeting_smalltalk | 57 | 8 | 22 |
| out_of_scope | 30 | 4 | 23 |

## Counts per language and split
| language | train | valid | test |
|---|---|---|---|
| hinglish | 303 | 38 | 114 |
| hindi | 112 | 17 | 83 |
| english | 155 | 23 | 81 |

| language (% of split) | train | valid | test |
|---|---|---|---|
| hinglish | 53.2 | 48.7 | 41.0 |
| hindi | 19.6 | 21.8 | 29.9 |
| english | 27.2 | 29.5 | 29.1 |

## Sources
```
{
  "train": {
    "synthetic": 398,
    "seed": 172
  },
  "valid": {
    "seed": 26,
    "synthetic": 52
  },
  "test": {
    "handwritten": 44,
    "synthetic_verified": 234
  }
}
```

## Label check (blind re-label by a second, larger local model; disagreements dropped)
```
{
  "checked": 839,
  "disagreements": 387,
  "disagreement_rate": 0.4613,
  "unlabelled": 50,
  "checker_model": "mlx-community/Qwen2.5-7B-Instruct-4bit",
  "note": "label-check disagreements are model-vs-model; auto-dropped unless a human filled the CSV",
  "review_outcome": {
    "keep": 0,
    "fix": 0,
    "drop": 387,
    "unlabelled_dropped": 50
  }
}
```

## Leak check / cleaning
```
{
  "before": 652,
  "after_dedupe": 651,
  "dedupe_dropped": {
    "exact_duplicate": 1
  },
  "leak_removed": 3,
  "leak_check_clean": true,
  "per_intent": {
    "order_status": 67,
    "cancel_order": 61,
    "refund_status": 52,
    "return_request": 27,
    "payment_issue": 23,
    "complaint": 30,
    "talk_to_human": 30,
    "update_details": 100,
    "product_query": 69,
    "callback_request": 90,
    "greeting_smalltalk": 65,
    "out_of_scope": 34
  },
  "intents_below_min_for_train": {
    "order_status": 67,
    "cancel_order": 61,
    "refund_status": 52,
    "return_request": 27,
    "payment_issue": 23,
    "complaint": 30,
    "talk_to_human": 30,
    "update_details": 100,
    "product_query": 69,
    "callback_request": 90,
    "greeting_smalltalk": 65,
    "out_of_scope": 34
  }
}
```

## Split (stratified; FT4 subsets)
```
{
  "train": 570,
  "valid": 78,
  "valid_frac": 0.12,
  "max_per_intent": null,
  "seed": 42,
  "subsets": {
    "150": 150,
    "300": 300
  }
}
```

## 10 random examples: train

- `product_query` (hinglish): mujhe wo kurta kitna price ka hai jaldi
- `refund_status` (hinglish): mera refund kab tak milega
- `order_status` (hinglish): haan ji meri order number OD 7731 arre aaya tha bhaiya kab tak aayega
- `callback_request` (english): next call 9 baje
- `greeting_smalltalk` (hinglish): hi bhaiya kab aayega
- `callback_request` (hinglish): abhi busy hu, toh shaam ko call kariye
- `greeting_smalltalk` (hinglish): yaar kab milega
- `talk_to_human` (english): let me talk to a real person not a bot
- `update_details` (hindi): mujhe मेरा ऑर्डर ये डिलीवरी का पता बदलना है arre arre, ये तीन बजे आना है
- `order_status` (hinglish): mujhe order kab tak pahunch sakta hai abhi tak nahi aaya

## 10 random examples: valid

- `talk_to_human` (hinglish): bhaiya manager se baat karwa do please
- `talk_to_human` (hinglish): bot se nahi bolna kisi agent ko do
- `product_query` (english): phone 5g hai kya mujhe milega
- `cancel_order` (english): cancelled order kab tak nahi hua
- `payment_issue` (english): upi payment stuck at pending amount deducted
- `callback_request` (hinglish): kal dopahar mein phone karna
- `update_details` (hinglish): email id update kar do purana wali ka
- `refund_status` (hinglish): refund kab tak nahi aaya arre
- `order_status` (english): mera order kal nahi pahunch raha hai
- `order_status` (english): 500 arre order kab tak pahunch sakta hai

## 10 random examples: test

- `out_of_scope` (english): what is the capital of australia
- `order_status` (hinglish): arre order kahan atka hai kuch pata hi nahi chal raha
- `greeting_smalltalk` (hinglish): hello kaun bol raha hai
- `order_status` (english): my package was supposed to arrive monday still nothing
- `product_query` (hinglish): kya ye jacket large size mein available hai
- `order_status` (hindi): ऑर्डर नंबर 66218 अभी कहाँ पहुँचा
- `cancel_order` (english): can you stop my order i ordered it by mistake
- `talk_to_human` (hinglish): agent ko phone do please
- `out_of_scope` (hindi): मेरे गैस सिलेंडर की बुकिंग करवाइए
- `talk_to_human` (hinglish): mujhe kisi real insaan se baat karni hai
