## Results

Fine-tuning financial instruction data with LoRA on Apple MLX. Perplexity is measured on held-out test answers (lower is better); a reduction means the tuned model predicts the reference answers more confidently than the base model. Loss and perplexity figures are shown as base value to tuned value.

| Model | Base checkpoint | Status | LoRA | Train time | Base PPL | Tuned PPL | PPL reduction |
|-------|-----------------|--------|------|-----------|----------|-----------|---------------|
| `qwen2.5-1.5b` | mlx-community/Qwen2.5-1.5B-Instruct-4bit | trained | rank 8, 8 layers | 114.2s | 6.8 | 5.946 | 12.6% |
| `llama-3.2-1b` | mlx-community/Llama-3.2-1B-Instruct-4bit | trained | rank 8, 8 layers | 114.7s | 9.81 | 7.425 | 24.3% |
| `smollm2-1.7b` | mlx-community/SmolLM2-1.7B-Instruct | trained | rank 8, 8 layers | 84.5s | 5.732 | 5.018 | 12.4% |
| `deepseek-r1-1.5b` | mlx-community/DeepSeek-R1-Distill-Qwen-1.5B-4bit | trained | rank 8, 8 layers | 112.6s | 11.033 | 10.051 | 8.9% |

### Charts

![Test perplexity: base vs fine-tuned](results/chart_perplexity.svg)

![Perplexity reduction](results/chart_reduction.svg)

![Training wall time](results/chart_traintime.svg)

![Generation throughput](results/chart_throughput.svg)

An interactive dashboard with the same charts is at [`results/report.html`](results/report.html).

### Per-model detail

### `qwen2.5-1.5b` (mlx-community/Qwen2.5-1.5B-Instruct-4bit)

- Base model: mlx-community/Qwen2.5-1.5B-Instruct-4bit
- Training: 120 iters, batch 4, 8 LoRA layers (rank 8), 114.2s wall time, 702.5 tok/s training throughput
- Validation loss: 3.102 to 1.39
- Test perplexity (completion-only): 6.8 to 5.946 (12.6% lower)
- Generation throughput: 84.6 tok/s

Sample prompt: *How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: Raising finance to build a home for your family involves several steps, including planning, budgeting, and securing funding. Here’s an overview of the process:

1. **Define Your Needs**: Determine how much money you need to build your home. This includes land costs, construction materials, labor, permits, and any additional expenses.

2. **Create a Budget**: Develop an accurate budget that covers all aspects of the project from start to finish. Include estimates for each component, including land acquisition costs.

3. **Research Funding Options**: Explore various sources of funding available in your area:
   -
- Tuned: I would recommend that you start by researching the type of home and its location. You can then look into financing options such as a mortgage, which is typically offered to buyers who have good credit scores and down payments. If you don't qualify for a traditional mortgage, there are other options such as FHA loans or VA loans that offer more flexible terms. You can also look into purchasing an existing home and then selling it later, which is a good option if you don't have enough down payment or your credit score isn't high. You can also look into purchasing land and building the home yourself, which

### `llama-3.2-1b` (mlx-community/Llama-3.2-1B-Instruct-4bit)

- Base model: mlx-community/Llama-3.2-1B-Instruct-4bit
- Training: 120 iters, batch 4, 8 LoRA layers (rank 8), 114.7s wall time, 777.1 tok/s training throughput
- Validation loss: 3.874 to 1.312
- Test perplexity (completion-only): 9.81 to 7.425 (24.3% lower)
- Generation throughput: 109.3 tok/s

Sample prompt: *How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: Raising finance to build a home for your family can be challenging, but there are several steps you can take to increase your chances of securing the funds needed:

1. **Create a budget and financial plan**: Start by creating a detailed budget that outlines all your income sources, expenses, debts, and savings goals. This will help you identify areas where you can cut back to free up more money for a home loan.

2. **Check your credit score**: Your credit score plays a significant role in determining whether you'll be approved for a mortgage or not. A good credit score can help you qualify
- Tuned: To raise finance, you should be able to provide a 10% deposit for the purchase of your home. You can also use other options such as saving up or using savings and investments, which are typically used to buy a house.

### `smollm2-1.7b` (mlx-community/SmolLM2-1.7B-Instruct)

- Base model: mlx-community/SmolLM2-1.7B-Instruct
- Training: 120 iters, batch 2, 8 LoRA layers (rank 8), 84.5s wall time, 814.5 tok/s training throughput
- Validation loss: 2.745 to 1.465
- Test perplexity (completion-only): 5.732 to 5.018 (12.4% lower)
- Generation throughput: 48.3 tok/s

Sample prompt: *How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: Raising finance to build a home for your family can be challenging, but there are several options you could consider:

1. Personal Savings: The most straightforward way is to use your own savings or emergency fund for the purpose of building a home. This method can be less stressful and you won't have to worry about interest rates, but it may require significant financial sacrifices in the short term.

2. Home Equity Loan: If your home is worth more than what you owe on it, you can use this equity to borrow money for a down payment or other expenses. This method allows you to
- Tuned: You can raise finance to build a home for your family by using various methods. Here are some options:

1. Personal Savings: Start saving money from each paycheck and use it to build a home fund. 

2. Home Equity Loan or Line of Credit: If you have an existing mortgage, you can take out a loan against the equity in your home to use for building. 

3. Home Equity Credit Card: Some credit cards offer cash-back rewards or low interest rates that can be used towards home improvements, including building a new home.

4. Rent to Own:

### `deepseek-r1-1.5b` (mlx-community/DeepSeek-R1-Distill-Qwen-1.5B-4bit)

- Base model: mlx-community/DeepSeek-R1-Distill-Qwen-1.5B-4bit
- Training: 120 iters, batch 4, 8 LoRA layers (rank 8), 112.6s wall time, 680.4 tok/s training throughput
- Validation loss: 3.804 to 2.117
- Test perplexity (completion-only): 11.033 to 10.051 (8.9% lower)
- Generation throughput: 90.6 tok/s

Sample prompt: *How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: Okay, so I need to figure out how to raise finance for building a home. Hmm, where do I start? Well, first off, I guess the main thing is understanding what exactly I need to build. A home for my family probably means a place where all of us can live together comfortably, right? So maybe it's not just one person building the house; everyone needs to contribute. That makes sense.

Now, raising finance... I think that means getting money from people or businesses who can help build the home. But how do you actually get started? Maybe through loans or grants?
- Tuned: To build a home for my family, I need to raise enough funds. How can I do that?
