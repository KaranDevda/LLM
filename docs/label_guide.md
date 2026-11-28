# Label guide

Domain: customer-support calls for a generic Indian online store (UPI + card payments).
Inputs look like speech-to-text: lowercase, little punctuation, mixed Hindi/English, some transcription errors.

**Golden rule:** one utterance → exactly one intent. If there are two, label the one the caller needs solved **first**.
Fix this guide when you hesitate; never "fix" the test set to match a model.

## Intents

### order_status — where is my order / when will it arrive
- order kab tak aayega
- मेरा ऑर्डर कहाँ तक पहुँचा है
- where is my order OD 7731

### cancel_order — caller wants the order cancelled (before it is delivered)
- mujhe ye order cancel karna hai
- मुझे अपना ऑर्डर कैंसिल करना है
- please cancel my order I changed my mind

### refund_status — asking about a refund that is pending / not received
- refund abhi tak nahi aaya
- मेरा रिफंड अभी तक नहीं आया
- i returned the item still waiting for my refund

### return_request — wants to send a delivered product back (damaged, wrong, size)
- product kharab hai wapas karna hai
- मुझे ये सामान वापस करना है
- i received a broken phone i want to return it

### payment_issue — money problem *during* payment: debited but order failed, double debit, payment stuck. **Handoff: yes**
- paisa kat gaya order nahi hua
- मेरे कार्ड से पैसे कट गए पर ऑर्डर नहीं हुआ
- money got debited twice from my card

### complaint — anger / bad experience is the main point (rude staff, repeated failures). **Handoff: yes**
- delivery boy ne bahut badtameezi ki
- ये कितनी बकवास सर्विस है
- this is the worst service i have ever seen

### talk_to_human — explicitly asks for a person / agent / manager. **Handoff: yes**
- kisi insaan se baat karao
- मुझे किसी एजेंट से बात करनी है
- let me talk to a real person

### update_details — change address, phone, email, name on an order/account
- address change karna hai
- मुझे डिलीवरी का पता बदलना है
- i want to update my delivery address

### product_query — pre-purchase question about a product (specs, stock, size, warranty)
- ye phone 5G hai kya
- क्या ये मिक्सर वारंटी के साथ आता है
- does this come in other colours

### callback_request — asks to be called later (usually with a time)
- baad mein call karna 6 baje
- मुझे शाम को फोन कर लीजिए
- can you call me back tomorrow morning

### greeting_smalltalk — hello / filler / "I am listening" with no request
- hello haan ji bolo
- हेलो जी नमस्ते
- hi good morning

### out_of_scope — anything unrelated to the store
- aaj mausam kaisa hai
- आज क्रिकेट मैच का स्कोर क्या है
- what is the capital of australia

## Edge-case rules

1. **Refund + anger:** "refund nahi aaya, bahut bura service" → `complaint` if anger/bad service is the main point (several complaints, insults, "worst", repeated calls); otherwise `refund_status`. A plain "refund abhi tak nahi aaya" is `refund_status`.
2. **Two intents:** label the one the caller needs solved first. "pehle order cancel karo fir refund kab milega" → `cancel_order`.
3. **cancel vs return:** order not yet delivered → `cancel_order`; already received and caller wants to send it back → `return_request`.
4. **Money debited, order failed** → `payment_issue`, not `refund_status` (refund_status is only for a refund that was already promised/initiated).
5. **"Where is my refund" after a return** → `refund_status`.
6. **payment_issue vs complaint:** a payment problem described angrily is still `payment_issue` (the money problem is the thing to solve); pure venting with no concrete payment problem is `complaint`.
7. **Asks for a person AND describes a problem:** "agent se baat karao mera payment kat gaya" → `talk_to_human` (explicit request comes first).
8. **Greeting + request:** "hello bhaiya mera order kab aayega" → label the request (`order_status`); `greeting_smalltalk` only when there is nothing else.
9. **Callback with a problem:** "abhi busy hu shaam ko call karo refund ke bare mein" → `callback_request`.
10. **Product question about an existing order** ("jo phone mila wo 5G hai kya") → `product_query` unless a return/complaint is requested.
11. **Address/phone change on an active order** → `update_details`, even if the order is late.
12. **Bill/utility/other-company payments** (bijli ka bill) → `out_of_scope`.
13. **Transcription noise** ("kat gya", "ordr") never changes the label; label the meaning.

## Slots

- `order_id`: as heard, no normalisation beyond keeping it as a string: `"45821"`, `"OD 7731"`. Digits spoken in words are not converted.
- `amount`: a JSON **number** in rupees: "paanch sau" → `500`, "do hazaar" → `2000`, "1200 rupees" → `1200`.
- `payment_method`: one of `upi`, `card` (credit/debit), `netbanking`, `cod`, `wallet`; otherwise `null`. Only set when the caller actually mentions it.
- `time_reference`: the phrase **as spoken** ("kal shaam", "6 baje", "tomorrow morning"); never converted to a date.
- Missing slot → `null`. Never guess.

## language

- `hinglish`: Roman script mixing Hindi and English (or Hindi in Roman script).
- `hindi`: Devanagari script.
- `english`: plain English.
- Devanagari with a few English words → `hindi`. Roman-script Hindi → `hinglish`.
