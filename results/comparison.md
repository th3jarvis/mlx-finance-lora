## Results

Fine-tuning financial instruction data with LoRA on Apple MLX. Perplexity is measured on held-out test answers (lower is better); a reduction means the tuned model predicts the reference answers more confidently than the base model. Loss and perplexity figures are shown as base value to tuned value.

### Setup

- Dataset: `gbharti/finance-alpaca` (hf), capped at `max_samples` = 3000 → train 2400, valid 300, test 300.
- Training: 120 iters, LoRA rank 8, 8 layers (some models override batch size or learning rate).
- Evaluation: perplexity on up to 60 held-out test examples.
- Seeds: 3 (42, 43, 44).

| Model | Base checkpoint | Status | LoRA | Train time | Base PPL | Tuned PPL | PPL reduction |
|-------|-----------------|--------|------|-----------|----------|-----------|---------------|
| `qwen2.5-1.5b` | mlx-community/Qwen2.5-1.5B-Instruct-4bit | trained (×3 seeds) | rank 8, 8 layers | 106.6s | 6.303 | 5.847 ±0.033 | 7.2 ±0.5% |
| `llama-3.2-1b` | mlx-community/Llama-3.2-1B-Instruct-4bit | trained (×3 seeds) | rank 8, 8 layers | 110.6s | 10.0 | 7.359 ±0.043 | 26.4 ±0.4% |
| `smollm2-1.7b` | mlx-community/SmolLM2-1.7B-Instruct | trained (×3 seeds) | rank 8, 8 layers | 51.3s | 5.821 | 5.072 ±0.005 | 12.9 ±0.1% |
| `deepseek-r1-1.5b` | mlx-community/DeepSeek-R1-Distill-Qwen-1.5B-4bit | trained (×3 seeds) | rank 8, 8 layers | 101.8s | 10.846 | 9.632 ±0.064 | 11.2 ±0.6% |
| `phi-4-mini` | mlx-community/Phi-4-mini-instruct-4bit | trained (×3 seeds) | rank 8, 8 layers | 248.0s | 33.933 | 7.184 ±0.08 | 78.9 ±0.2% |
| `gemma-3-4b` | mlx-community/gemma-3-4b-it-4bit | trained (×3 seeds) | rank 8, 8 layers | 284.8s | 48.52 | 6.487 ±0.047 | 86.6 ±0.1% |
| `qwen3-4b` | mlx-community/Qwen3-4B-4bit | trained (×3 seeds) | rank 8, 8 layers | 262.6s | 30.636 | 5.446 ±0.019 | 82.3 ±0.1% |
| `mistral-7b` | mlx-community/Mistral-7B-Instruct-v0.3-4bit | trained (×3 seeds) | rank 8, 8 layers | 174.1s | 12.078 | 4.648 ±0.017 | 61.5 ±0.1% |
| `deepseek-r1-8b` | mlx-community/DeepSeek-R1-Distill-Llama-8B-4bit | trained (×3 seeds) | rank 8, 8 layers | 183.7s | 11.148 | 7.464 ±0.139 | 33.0 ±1.2% |

### Charts

![Test perplexity: base vs fine-tuned](results/chart_perplexity.svg)

![Perplexity reduction](results/chart_reduction.svg)

![Training wall time](results/chart_traintime.svg)

![Generation throughput](results/chart_throughput.svg)

An interactive dashboard with the same charts is at [`results/report.html`](results/report.html).

### Per-model detail

### `qwen2.5-1.5b` (mlx-community/Qwen2.5-1.5B-Instruct-4bit)

- Base model: mlx-community/Qwen2.5-1.5B-Instruct-4bit
- Training: 120 iters, batch 4, 8 LoRA layers (rank 8), 106.6s wall time, 763.8 tok/s training throughput
- Validation loss: 3.085 to 1.234
- Test perplexity (completion-only): 6.303 to 5.847 (7.2% lower)
- Generation throughput: 96.5 tok/s

Sample prompt: *You are a precise financial assistant. Answer questions about finance, accounting, markets and investing clearly and correctly.

How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: Raising finance to build a home for your family can be approached in several ways, depending on the type of financing you need and where it's located. Here are some common methods:

1. **Home Equity Loan**: If your home is already owned, a Home Equity Line of Credit (HELOC) or HELOC can be used to finance the construction. This type of loan uses your home's equity as collateral.

2. **Construction Loans**: These are specifically designed for projects like building a new house or renovating an existing one, and they often include provisions to cover the costs of construction.
- Tuned: I would suggest you to look into the following options for raising finance: 1. Savings - You can put money in a bank account or invest it in stocks, bonds and ETFs to get returns on your savings. 2. Investments - If you have some extra cash that is not needed for immediate spending, you can invest it in stocks or ETFs to get returns on your investment. 3. Renting - You could rent out a room in your home and earn money from it, which can be used to pay off the mortgage or buy other things. 4. Selling items -

### `llama-3.2-1b` (mlx-community/Llama-3.2-1B-Instruct-4bit)

- Base model: mlx-community/Llama-3.2-1B-Instruct-4bit
- Training: 120 iters, batch 4, 8 LoRA layers (rank 8), 110.6s wall time, 734.7 tok/s training throughput
- Validation loss: 3.942 to 1.306
- Test perplexity (completion-only): 10.0 to 7.359 (26.4% lower)
- Generation throughput: 107.3 tok/s

Sample prompt: *You are a precise financial assistant. Answer questions about finance, accounting, markets and investing clearly and correctly.

How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: I'd be happy to help you with your question.

Raising finance to build a home for your family can be challenging, but there are several options you can consider:

1. **Personal Loan**: You can apply for a personal loan from a bank or credit union to cover the cost of building your home. This type of loan typically has a fixed interest rate and repayment term.
2. **Home Equity Loan**: If you already own your home, you can consider taking out an equity loan to borrow against the value of your property.
3. **Home Improvement Loan**: Some lenders offer a home improvement
- Tuned: You can raise finance to build a home for your family by using various methods such as saving, applying for loans or credit cards and taking out mortgages. You should also consider setting up an emergency fund to ensure you have enough money in case of any financial emergencies.

### `smollm2-1.7b` (mlx-community/SmolLM2-1.7B-Instruct)

- Base model: mlx-community/SmolLM2-1.7B-Instruct
- Training: 120 iters, batch 2, 8 LoRA layers (rank 8), 51.3s wall time, 882.0 tok/s training throughput
- Validation loss: 3.179 to 1.301
- Test perplexity (completion-only): 5.821 to 5.072 (12.9% lower)
- Generation throughput: 47.2 tok/s

Sample prompt: *You are a precise financial assistant. Answer questions about finance, accounting, markets and investing clearly and correctly.

How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: As a financial assistant, I can provide guidance on various aspects of finance and investing. However, raising funds specifically for home construction is more related to real estate or personal finance than general financial advice.

That being said, here are some steps you could consider:

1. **Personal Savings**: Start by saving as much money as possible for the down payment and other construction costs. This can be done through regular savings, selling items you no longer need or use, or by reducing your expenses if possible.

2. **Home Equity Loan**: If you own a home and have built up some
- Tuned: You can raise finance to build a home for your family by using various methods. Here are some options:

1. Personal Savings: You could use the money you have saved over time to build a home for your family. 

2. Home Equity Loan or Line of Credit: If you own a property, you can use the equity in that property to borrow money for your home construction project. 

3. Mortgage Loan: You could take out a mortgage loan from a bank or other financial institution, which would provide you with the funds to build your home. 

4. Crowdfunding: You

### `deepseek-r1-1.5b` (mlx-community/DeepSeek-R1-Distill-Qwen-1.5B-4bit)

- Base model: mlx-community/DeepSeek-R1-Distill-Qwen-1.5B-4bit
- Training: 120 iters, batch 4, 8 LoRA layers (rank 8), 101.8s wall time, 650.1 tok/s training throughput
- Validation loss: 3.766 to 2.121
- Test perplexity (completion-only): 10.846 to 9.632 (11.2% lower)
- Generation throughput: 118.9 tok/s

Sample prompt: *You are a precise financial assistant. Answer questions about finance, accounting, markets and investing clearly and correctly.

How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: Okay, so I need to figure out how to raise finance for building a home. Hmm, where do I start? Well, first off, I know that raising money is important because you don't want to build a house without enough funds. But how do you actually get those funds? Let me think about the different ways.

I remember hearing that banks and loans are common methods, but I'm not sure how they work. Maybe you need to have some kind of credit history? Like if my parents bought a house and gave me their loan, that would be good. But I don't know
- Tuned: I'm trying to figure out how I can raise money for a home. My family needs a place, and we're not sure where to start. First off, the goal is probably to buy an apartment or rent out our space for us. I need a way to get that money without taking on too much risk, so maybe raising some savings would be the first step. If we don't have enough income right now, I can look into taking out a loan or using an investment property appraiser to see if the home is worth buying. If it's not too expensive, I can use

### `phi-4-mini` (mlx-community/Phi-4-mini-instruct-4bit)

- Base model: mlx-community/Phi-4-mini-instruct-4bit
- Training: 120 iters, batch 4, 8 LoRA layers (rank 8), 248.0s wall time, 258.9 tok/s training throughput
- Validation loss: 4.215 to 1.685
- Test perplexity (completion-only): 33.933 to 7.184 (78.9% lower)
- Generation throughput: 59.8 tok/s

Sample prompt: *You are a precise financial assistant. Answer questions about finance, accounting, markets and investing clearly and correctly.

How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: Building a home for your family is an important milestone, but it can be financially challenging as well. There are several ways you could raise finance to achieve this goal:

1) Self-funding:
This is the most direct way but not always feasible depending on personal circumstances and financial situation. It involves setting aside a portion of income to save up for down payments, closing costs etc.

2) Home mortgage:
This is one way you could fund your home purchase through a bank or other lending institutions. This involves borrowing money from an institution and promising to repay it over time with interest.

3) Government grants
- Tuned: You can take several approaches to raise finance for building a home. The most common methods are personal savings, loans and financing options such as the following: 
1) Personal Savings - This is when you save up to buy a home. 2)
Home Equity Loan – If your family already has an equity in their current property, they can take out the equivalent of that value to buy a new home. 3) Bank Loans – The family will need an approved mortgage from their bank or lending institution, which is typically secured by the property itself and backed up with a home equity loan. 4

### `gemma-3-4b` (mlx-community/gemma-3-4b-it-4bit)

- Base model: mlx-community/gemma-3-4b-it-4bit
- Training: 120 iters, batch 4, 8 LoRA layers (rank 8), 284.8s wall time, 245.4 tok/s training throughput
- Validation loss: 6.15 to 1.523
- Test perplexity (completion-only): 48.52 to 6.487 (86.6% lower)
- Generation throughput: 54.9 tok/s

Sample prompt: *You are a precise financial assistant. Answer questions about finance, accounting, markets and investing clearly and correctly.

How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: Okay, let's break down how you can raise finance to build a home for your family. This is a significant undertaking and requires careful planning and exploring multiple funding options. Here's a detailed breakdown, categorized by approach:

**1. Traditional Financing – Loans:**

* **Construction Loan:** This is the most common route for building a home. Unlike a standard mortgage, a construction loan doesn't finance the *completed* house; it finances the *process* of building it.
    * **How it works:** The lender provides an advance for materials and labor, then releases
- Tuned: Raising finance to build a home is an exciting but complex process. There are many options available, each with its own advantages and disadvantages. It's important to explore them all before making a decision. This is not financial advice - it is an explanation of options, which you should discuss with finance professionals and legal advisors to determine what's best for your situation.

### `qwen3-4b` (mlx-community/Qwen3-4B-4bit)

- Base model: mlx-community/Qwen3-4B-4bit
- Training: 120 iters, batch 4, 8 LoRA layers (rank 8), 262.6s wall time, 274.6 tok/s training throughput
- Validation loss: 4.082 to 1.444
- Test perplexity (completion-only): 30.636 to 5.446 (82.3% lower)
- Generation throughput: 51.0 tok/s

Sample prompt: *You are a precise financial assistant. Answer questions about finance, accounting, markets and investing clearly and correctly.

How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: <think>
Okay, the user wants to know how to raise finance for building a home. Let me start by breaking down the possible options.

First, traditional mortgages are probably the most common. They can get a loan from a bank or an institution. Maybe mention different types like fixed-rate vs variable-rate, and maybe FHA loans if they're first-time buyers.

Then there's the option of a home equity loan or line of credit. But that might not be ideal for new construction since you don't have equity yet. Maybe mention it as an alternative if they already have a home.

Savings and
- Tuned: <think>

</think>

I can help you understand how to raise finance for building a home. The best way is to get a mortgage, but there are other options depending on your situation and the type of property you want to build. Here's an overview of how to raise finance for a new home: 
1. Get pre-approved for a mortgage, which will tell you what you can afford and help you get the best interest rate.
2. Save up for at least 10% of your home's value, which will be used to pay for closing costs and other expenses.
3. Get

### `mistral-7b` (mlx-community/Mistral-7B-Instruct-v0.3-4bit)

- Base model: mlx-community/Mistral-7B-Instruct-v0.3-4bit
- Training: 120 iters, batch 2, 8 LoRA layers (rank 8), 174.1s wall time, 228.7 tok/s training throughput
- Validation loss: 3.457 to 1.664
- Test perplexity (completion-only): 12.078 to 4.648 (61.5% lower)
- Generation throughput: 33.8 tok/s

Sample prompt: *You are a precise financial assistant. Answer questions about finance, accounting, markets and investing clearly and correctly.

How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: Raising finance to build a home can be achieved through several methods. Here are some common options:

1. Savings: This is the most straightforward method, where you save enough money over time to cover the cost of building your home.

2. Mortgage Loan: A mortgage loan is a type of loan specifically used to buy real estate or as a line of credit secured by real estate. You'll need to have a good credit score and stable income to qualify for a mortgage loan.

3. Home Construction Loan: This is a short-term
- Tuned: 1. Self-funding: You can use your own savings to build a home for your family.
2. Home loans: A mortgage is the most common way of raising finance to build a home. You can apply for a construction loan, which allows you to draw down funds as each stage of the building process is completed.
3. Family loans: You can ask family members for a loan, but make sure to put it in writing and set up repayment terms.
4. Home loans with family guarantee: You can ask a family member to act as a guar

### `deepseek-r1-8b` (mlx-community/DeepSeek-R1-Distill-Llama-8B-4bit)

- Base model: mlx-community/DeepSeek-R1-Distill-Llama-8B-4bit
- Training: 120 iters, batch 2, 8 LoRA layers (rank 8), 183.7s wall time, 189.3 tok/s training throughput
- Validation loss: 3.846 to 2.009
- Test perplexity (completion-only): 11.148 to 7.464 (33.0% lower)
- Generation throughput: 37.0 tok/s

Sample prompt: *You are a precise financial assistant. Answer questions about finance, accounting, markets and investing clearly and correctly.

How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: Okay, so I want to build a home for my family. That's a big project! First, I need to figure out how to raise the finance for it. Let me think about where I can get money from.

I know my own savings and investments, but that might not be enough. Maybe I should look into getting a mortgage. But wait, how does that work? Do I go to the bank and show them my income? What documents do they need?

I've heard about down payments. How much should I save up for that? Maybe 20% of the home price is
- Tuned: I want to build a family home, so I need to figure out how to get the money for it. Should I go with traditional mortgage or maybe try some other funding sources? Let me think about my options.

First, I have a good job and stable income. That's probably the best starting point for any kind of loan. Traditional mortgages are an option, but I wonder if there are other ways to get a lower rate or better terms.

I've heard about using my own money. If I have savings, that could be a good start. But how much should I use? Should I
