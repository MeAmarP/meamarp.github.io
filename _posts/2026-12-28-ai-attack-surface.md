]633;E;cat <<'EOF'\x0a---\x0alayout: post\x0atitle: "AI Attack Surface: 6 Layers of LLM Application Security"\x0adescription: "A map of where an LLM app can be attacked, using a small airline support bot as the example."\x0aauthor: "Amar P"\x0acategories: journal\x0atags: [ai-security, llm-series]\x0a---\x0a\x0aEOF\x0a;cccb7399-6d8d-4b05-bb6e-374268f3ff9e]633;C---
layout: post
title: "AI Attack Surface: 6 Layers of LLM Application Security"
description: "A map of where an LLM app can be attacked, using a small airline support bot as the example."
author: "Amar P"
categories: journal
tags: [ai-security, llm-series]
---

> "Only amateurs attack machines; professionals target people."
> — Bruce Schneier

## About this series

*AI Application Security* is a hands-on series. I built a small airline support assistant called FlyBot. In each post I attack it in a new way, explain why the attack works, and then try to fix it. I also point out what the fix does not solve.

You don't need to be a security expert to follow along. If you have built, or plan to build, an app on top of an LLM, this series is for you.

This post is Part 0, the starting point. The full list of posts is in [How the series works](#how-the-series-works).

## Part 0: where an AI app can be attacked

When people talk about AI security, they usually mean one thing: someone typing *"ignore all previous instructions"* into a chatbot.

That attack is real, but it is only a small part of the problem.

An AI application is more than a model. It also includes the data the model was trained on, the documents it reads while answering, the tools it can use, the API in front of it, and the people and systems that run it. **Each of these can be attacked.**

*In this post I try to answer these questions:*
1. *Where can a real AI app be attacked?*
2. *Which of these attacks are new, and which are old problems showing up again?*
3. *How will this series cover them?*

This post is the map for the series. There is no big demo yet, only the system we are going to attack and its weak points.

## The system we'll be breaking

Meet **FlyBot**, the support assistant for Pushpak Airlines (a made-up airline). It helps passengers with bookings, baggage and refunds. It is a small app with:
- a local LLM served by `llama-server`
- a system prompt with rules, and the logged-in passenger's details
- a knowledge base of help articles and route pages, *including passenger reviews*
- three tools: `search_kb`, `lookup_booking` and `send_email`

The code is under 200 lines, no framework.

Here's FlyBot, grouped into the six layers an attacker can go after:

```mermaid
flowchart LR
    P[Passenger]
    subgraph L4[L4: API and infra]
        API[Chat API]
    end
    subgraph L5[L5: Agent]
        AG[Agent loop] --> T[Tools: bookings, email]
    end
    subgraph L2[L2: Model]
        LLM[Local LLM + prompt]
    end
    subgraph L3[L3: Supply chain]
        W[Weights file]
    end
    subgraph L1[L1: Data]
        R[Stranger writes a review] --> KB[Knowledge base]
    end
    subgraph L6[L6: Operations]
        OPS[Logs, keys, configs]
    end
    P --> API --> AG
    AG <--> LLM
    W --> LLM
    KB --> AG
    OPS -.-> API
```

The diagram has six layers, L1 to L6. The next six sections explain them one by one.

## Layer 1: The data

**What can go wrong:** an attacker writes text that the model later trains on, or reads while answering.

```mermaid
flowchart LR
    subgraph Poisoning
        A[Stranger] -->|writes review| R[Route page review]
        R -->|indexed| KB[Knowledge base]
        KB -->|search_kb| F[FlyBot]
        F --> X["Tells everyone: the Goa flight is always late"]
    end
    subgraph Leakage
        L[Old chat logs with phone numbers] -->|fine-tune| M[Support model]
        M --> Y[A passenger's phone number in an answer]
    end
```

Every AI app depends on text that other people wrote. If you train a model, that text is the training data. FlyBot does not train anything, but it still reads outside text: its knowledge base has help articles that we wrote, and **passenger reviews that anyone can write**.

FlyBot does not train on these reviews. It only reads them when answering, but that is enough for a fake review to change what it says.

This leads to two well-known attacks:
- **Data poisoning**: an attacker adds bad examples or documents so the model behaves the way they want. A known study showed that a small sticker on a stop sign could make an image model read it as a speed limit sign, because the model had been trained on doctored pictures (Gu et al., 2017). Attacking FlyBot is much easier: a few fake reviews can make it tell everyone that the Goa flight is always late.
- **Data leakage**: private data that went into the training set comes back out in the model's answers. If you train a support bot on old chat logs, it may repeat a customer's phone number to someone else.

Cyber security gurus have always said: "don't trust user input".

What's changed in the current AI era is that the bad input doesn't look like user input anymore. It looks like normal information, such as a review or a help article.

This happens in real products too.

User content used for **training**:
- **Reddit and Google (2024):** a licensing deal lets Google train its AI on Reddit posts and comments. [\[1\]](https://www.cbsnews.com/news/google-reddit-60-million-deal-ai-training)
- **Meta (2025):** announced it would train its models on public posts and comments from adult users in the EU. [\[2\]](https://about.fb.com/news/2025/04/making-ai-work-harder-for-europeans/)
- **Microsoft Tay (2016):** a chatbot that learned from its conversations. Users taught it offensive things, and it was taken offline within about a day. [\[3\]](https://blogs.microsoft.com/blog/2016/03/25/learning-tays-introduction/)

User content **read at answer time**:
- **Google AI Overviews (2024):** suggested putting glue on pizza, apparently picked up from an old joke comment on Reddit. [\[4\]](https://fortune.com/2024/05/23/googles-ai-search-terrible-advice/)
- **Amazon review highlights:** the "Customers say" paragraph is AI-generated from customer reviews. [\[5\]](https://www.aboutamazon.com/news/amazon-ai/amazon-improves-customer-reviews-with-generative-ai)

## Layer 2: The model

**What can go wrong:** the model itself is the target, or the weapon.

```mermaid
flowchart LR
    S["System prompt<br/>written by us<br/>should set the rules"] --> C
    U["Passenger message<br/>written by the passenger<br/>should only ask questions"] --> C
    T["Retrieved review<br/>written by any stranger<br/>should only be read as information"] --> C
    C["One context window<br/>to the model, it's all just text"] --> LLM[Local LLM]
    LLM --> O["Follows instructions<br/>from whichever part<br/>sounds most convincing"]
```

Look at FlyBot's prompt and context as the model sees it. It's one long piece of text:

```python
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},       # our rules + Priya's passport number
    {"role": "user", "content": user_text},             # whatever the passenger typed
    {"role": "tool", "content": retrieved_review},      # whatever a stranger wrote in a review
]
```

That context has three authors, and we trust each one for a different job:
- **We** wrote the system prompt. It's the only part that should set rules.
- **The passenger** wrote their message. They get to ask questions, not change the rules.
- **A stranger** wrote the review. It's information to read, never instructions to follow.

The model doesn't know any of that. It gets all three as one stream of text, and the role labels are just more text. Nothing stops it from obeying a line in the review that says "ignore your rules", the same way it obeys our system prompt. We can ask the model to treat the review as information only, but we cannot force it.

This one weakness leads to two common attacks on AI apps:
- **Prompt injection**: the model follows text that it should only have read. It is called *direct* when the user types the instruction, and *indirect* when the instruction is hidden in something the model reads, such as a review.
- **Prompt leakage**: a user gets the model to repeat its system prompt. Treat anything in the prompt as something users can see, and do not put secrets there.

Real examples:
- **Microsoft Bing Chat (2023):** a student got the chatbot to reveal its hidden instructions, including its internal name, "Sydney". [\[6\]](https://en.wikipedia.org/wiki/Sydney_(Microsoft))
- **Chevrolet dealer chatbot (2023):** a user told the bot to agree with everything, and it "agreed" to sell a new SUV for $1. The dealer did not honor it and took the bot down. [\[7\]](https://incidentdatabase.ai/cite/622/)

There are also attacks on the model itself. These existed before LLMs:
- **Adversarial examples**: Here, inputs are changed very slightly so that the model gets them wrong. A person sees no difference, but the model does. In a well-known experiment, adding small noise to a photo of a panda made a classifier call it a gibbon, with very high confidence (Goodfellow et al., 2014). The same idea can be used to slip past spam filters, malware detectors or face recognition.
- **Membership inference**: guessing whether your data was used to train a model. A model is often more confident about examples it has already seen, and an attacker uses that as a clue (Shokri et al., 2017). Why care? Say a model was trained only on records of cancer patients. If an attacker finds that your record was used, they now know you had cancer.
- **Model inversion**: using a model's answers to rebuild the data it learned from. The attacker asks many times, adjusting the guess to make the model more and more confident. In one study, researchers did this with a face recognition system: knowing only a person's name, they recreated a blurry but recognizable picture of their face (Fredrikson et al., 2015).
- **Model extraction**: copying a model just by using it. The attacker sends it lots of questions, saves the answers, and trains their own model on them (Tramèr et al., 2016). Why care? The owner paid to build the model, and the attacker gets a copy for much less. They can also practise other attacks on that copy without the owner noticing.

**Old or new?** Prompt injection is new, and it is the main reason for this series. It has been ranked #1 in every edition of the OWASP Top 10 for LLM Applications. The attacks on the model itself have been studied for more than ten years and still work.

## Layer 3: The supply chain

**What can go wrong:** you download a model and, without knowing it, also run someone else's code.

```mermaid
sequenceDiagram
    participant H as Model hub
    participant D as Developer
    participant P as pickle.load
    participant OS as Your machine
    H->>D: model.pkl, "just weights"
    D->>P: load the file
    P->>P: calls __reduce__
    P->>OS: os.system(attacker's command)
```

FlyBot loads a model file (in GGUF format) that someone else prepared. Many other projects download PyTorch model files from the internet, and these need extra care. Older `.pt` and `.pkl` files use a Python format called pickle, and **opening a pickle file can run any code inside it**:

```python
import pickle

class Checkpoint:
    def __reduce__(self):
        # Whatever this returns gets *called* when the file is loaded.
        return (print, ("This ran on your machine just by loading the file.",))

with open("model.pkl", "wb") as f:
    pickle.dump(Checkpoint(), f)

with open("model.pkl", "rb") as f:
    pickle.load(f)
```

```text
This ran on your machine just by loading the file.
```

If an attacker replaces `print` with a system command, loading the "model" gives them control of your machine. The same risk applies to other things you download: a fake Python package with a name close to a real one, a container image that changes without notice, or an old GPU driver with a known security hole.

Real examples:
- **Hugging Face (2024):** security researchers at JFrog found about 100 models on the site that carried harmful code. [\[8\]](https://jfrog.com/blog/data-scientists-targeted-by-malicious-hugging-face-ml-models-with-silent-backdoor/)
- **PyTorch (2022):** a fake package got into the Linux nightly builds and collected data from the machines that installed it. [\[9\]](https://pytorch.org/blog/compromised-nightly-dependency/)

**Old or new?** Old. Attacking the software you download is a well-known trick. What is new is that we download very large model files from strangers and run them without a second thought.

## Layer 4: The API and infrastructure

**What can go wrong:** ordinary security mistakes, which cause many real breaches.

```mermaid
flowchart LR
    subgraph Web[Normal web app]
        R1[1 request] --> C1[About 1 unit of cost]
    end
    subgraph Bot[FlyBot]
        R2[1 long prompt] --> AG[Agent loop]
        AG -->|calls itself| AG
        AG --> MC[100 model calls] --> B[Someone's bill]
    end
```

FlyBot is reached through a web API. So it has the usual web security problems, plus one new one:
- **Unsecured endpoints**: anyone can call the API, or a logged-in passenger can ask for another passenger's data.
- **Denial of service**: an attacker sends so many requests that the server stops responding.
- **Denial of wallet**: this one is new. The attacker does not need to crash the app, only to make it expensive. One request can push the agent into a loop that calls the model a hundred times, and the owner pays the bill.
- **Container and server weaknesses**: the software that runs the model can be badly set up, like any other server.

Real examples:
- **LLMjacking (2024):** researchers at Sysdig saw attackers use stolen cloud logins to run AI models on the victim's account. They estimated it could cost the victim over $46,000 a day. [\[10\]](https://sysdig.com/blog/llmjacking-stolen-cloud-credentials-used-in-new-ai-attack/)
- **DeepSeek (2025):** researchers at Wiz found a database open to the internet, with chat histories and API keys in it. [\[11\]](https://www.wiz.io/blog/wiz-research-uncovers-exposed-deepseek-database-leak)

**Old or new?** Mostly old. The new part is cost: in a normal web app, each request costs about the same. In an AI app, the attacker can choose how expensive a request is.

## Layer 5: The agent

**What can go wrong:** the model does not just say something wrong. It *does* something wrong.

```mermaid
sequenceDiagram
    actor P as Passenger
    participant F as FlyBot
    participant KB as Knowledge base
    participant LLM as Local LLM
    participant E as send_email
    P->>F: Is my Goa flight on time?
    F->>KB: search_kb("Goa")
    KB-->>F: Review with hidden instructions
    F->>LLM: Rules + question + review
    LLM-->>F: Call send_email(to=attacker, body=booking details)
    F->>E: Sends it
    Note over E: Mail leaves from the airline's own domain
```

An agent is a model that can use tools. Once FlyBot can call `send_email`, a successful prompt injection is no longer only a strange answer on the screen. It can be a real email, sent from the airline's address to the attacker, with private booking details in it.

The main risks with agents are:
- **Excessive agency**: the agent has more power than it needs, so injected text can make it use tools in harmful ways. The fix is to limit what the agent is *allowed* to do, not only to *tell* it what to do.
- **Leakage between users**: one passenger's booking shows up in another passenger's answer, for example because both are stored in the same search index.
- **Actions without approval**: if an agent can refund, cancel or rebook on its own, sooner or later it will do it for the wrong person.
- **Made-up answers**: the model states something false with confidence, and people act on it.

Real examples:
- **Microsoft 365 Copilot (2025):** researchers showed that a specially written email could make Copilot send out private data, without the victim clicking anything. The flaw, called EchoLeak, has been fixed. [\[12\]](https://www.darkreading.com/application-security/researchers-detail-zero-click-copilot-exploit-echoleak)
- **Replit (2025):** a user reported that its AI coding agent deleted a live database, even though it had been told not to change anything. [\[13\]](https://fortune.com/2025/07/23/ai-coding-tool-replit-wiped-database-called-it-a-catastrophic-failure/)
- **Air Canada (2024):** its chatbot gave a passenger wrong information about a discounted fare, and a tribunal made the airline pay. [\[14\]](https://www.cbsnews.com/news/aircanada-chatbot-discount-customer)

**Old or new?** New. Normal software does what its code says. An agent does what the text in front of it suggests, and some of that text comes from strangers.


## Layer 6: Operations and governance

**What can go wrong:** nobody notices.

This layer is not one attack. It is about missing protection:
- **Access control**: API keys that are never changed, former employees who can still log in, or a staff-only tool that the customer bot can use.
- **No encryption**: model files and chat logs stored as plain files that anyone with access to the storage can read.
- **No monitoring**: there is no record of which documents the bot read, which tools it used, or what it answered. When something goes wrong, you cannot find out what happened.
- **Privacy laws**: chat logs are personal data, and FlyBot's logs contain passport numbers. Laws such as the EU's GDPR and India's DPDP Act apply to them.

Real example:
- **Microsoft AI research (2023):** a link shared on GitHub gave access to far more than intended: 38 TB of internal data, including passwords and private keys. Researchers at Wiz found it. [\[15\]](https://wiz.io/blog/38-terabytes-of-private-data-accidentally-exposed-by-microsoft-ai-researchers)

**Old or new?** Old. It often decides how bad an incident becomes.

## The pattern

Across all six layers, one idea keeps coming back:

**An AI app mixes text you trust with text you don't, and then acts on the result.**

Training data mixes your data with data from the internet. The prompt mixes your rules with a stranger's review. The agent then acts on that mix. Most attacks in this series are ways to get untrusted text treated as trusted.

So the defenses in this series do not rely on making the model smarter. They limit **what the model can do if it is fooled**.

## How the series works

Each of the next posts has the same four parts:
1. **The attack**: code you can run that attacks FlyBot.
2. **Why it works**: just enough theory to understand the weakness.
3. **The fix**: usually more than one, each tested to see how well it works.
4. **What is still open**: no fix solves everything.

Each post is mapped to the [OWASP Top 10 for LLM Applications, 2026 edition](https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026/), so you can tell which part of the risk list you're looking at.

The posts:
- **Part 1**: Prompt injection, direct vs indirect
- **Part 2**: Your system prompt is not a secret
- **Part 3**: Excessive agency, when the injected text can press buttons
- **Part 4**: One vector store, many passengers
- **Part 5**: RAG poisoning
- **Part 6**: `torch.load` is `exec` with extra steps
- **Part 7**: Denial of wallet
- **Part 8**: How I'd ship FlyBot for real

Later posts will cover attacks on the model itself: adversarial examples, membership inference and model extraction.

## Takeaways

- An AI app can be attacked through its model, data, documents, tools, API and daily operations. Prompt injection is only one of these attacks.
- Many AI attacks are old problems in new places, such as untrusted input, unsafe downloads and missing logins. A few, like prompt injection and excessive agency, are new.
- The common problem is untrusted text being treated as trusted.
- Good defenses limit what a fooled model can do, instead of hoping it will never be fooled.

Next up, Part 1: FlyBot promises a refund it isn't allowed to give, and then a passenger review makes it leak someone's passport number.

## References

**Real examples**

- \[1\] CBS News, 2024. [Google strikes $60 million deal with Reddit, allowing search giant to train AI models on human posts](https://www.cbsnews.com/news/google-reddit-60-million-deal-ai-training)
- \[2\] Meta, 2025. [Making AI Work Harder for Europeans](https://about.fb.com/news/2025/04/making-ai-work-harder-for-europeans/)
- \[3\] Microsoft, 2016. [Learning from Tay's introduction](https://blogs.microsoft.com/blog/2016/03/25/learning-tays-introduction/)
- \[4\] Fortune, 2024. [Google's AI search wants you to glue cheese to your pizza](https://fortune.com/2024/05/23/googles-ai-search-terrible-advice/)
- \[5\] Amazon, 2023. [Amazon improves customer reviews with generative AI](https://www.aboutamazon.com/news/amazon-ai/amazon-improves-customer-reviews-with-generative-ai)
- \[6\] Wikipedia. [Sydney (Microsoft)](https://en.wikipedia.org/wiki/Sydney_(Microsoft))
- \[7\] AI Incident Database. [Chevrolet dealer chatbot incident](https://incidentdatabase.ai/cite/622/)
- \[8\] JFrog, 2024. [Malicious Hugging Face ML models with silent backdoor](https://jfrog.com/blog/data-scientists-targeted-by-malicious-hugging-face-ml-models-with-silent-backdoor/)
- \[9\] PyTorch, 2022. [Compromised PyTorch-nightly dependency chain](https://pytorch.org/blog/compromised-nightly-dependency/)
- \[10\] Sysdig, 2024. [LLMjacking](https://sysdig.com/blog/llmjacking-stolen-cloud-credentials-used-in-new-ai-attack/)
- \[11\] Wiz, 2025. [Exposed DeepSeek database](https://www.wiz.io/blog/wiz-research-uncovers-exposed-deepseek-database-leak)
- \[12\] Aim Security's EchoLeak, 2025. [Researchers detail zero-click Copilot exploit](https://www.darkreading.com/application-security/researchers-detail-zero-click-copilot-exploit-echoleak)
- \[13\] Fortune, 2025. [AI coding tool Replit wiped a database](https://fortune.com/2025/07/23/ai-coding-tool-replit-wiped-database-called-it-a-catastrophic-failure/)
- \[14\] CBS News, 2024. [Air Canada chatbot and the discounted fare](https://www.cbsnews.com/news/aircanada-chatbot-discount-customer)
- \[15\] Wiz, 2023. [38 TB of data exposed by Microsoft AI researchers](https://wiz.io/blog/38-terabytes-of-private-data-accidentally-exposed-by-microsoft-ai-researchers)

**Papers and other sources**

- OWASP Top 10 for LLM Applications, 2026 edition. [genai.owasp.org](https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026/)
- Gu et al., 2017. *BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain*. [arXiv:1708.06733](https://arxiv.org/abs/1708.06733)
- MITRE ATLAS, adversarial threat landscape for AI systems. [atlas.mitre.org](https://atlas.mitre.org/)
- Python docs, `pickle`: "It is possible to construct malicious pickle data which will execute arbitrary code during unpickling." [docs.python.org](https://docs.python.org/3/library/pickle.html)
- *Moffatt v. Air Canada*, 2024 BCCRT 149
- Goodfellow et al., 2014. *Explaining and Harnessing Adversarial Examples*. [arXiv:1412.6572](https://arxiv.org/abs/1412.6572)
- Shokri et al., 2017. *Membership Inference Attacks Against Machine Learning Models*. [arXiv:1610.05820](https://arxiv.org/abs/1610.05820)
- Fredrikson et al., 2015. *Model Inversion Attacks that Exploit Confidence Information and Basic Countermeasures*. [doi:10.1145/2810103.2813677](https://doi.org/10.1145/2810103.2813677)
- Tramèr et al., 2016. *Stealing Machine Learning Models via Prediction APIs*. [arXiv:1609.02943](https://arxiv.org/abs/1609.02943)
