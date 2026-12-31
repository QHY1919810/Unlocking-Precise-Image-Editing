# How the editing protocol developed

Haoyu Qiu, Zhejiang University

This retrospective account was compiled on 1 January 2027 from project correspondence, experiment logs, program versions and protocol notes. Dates refer to internal work in UTC+8. The account distinguishes the author's research decisions from interventions that coding agents devised during individual runs.

## 24 December 2026. Choosing the unit of experimentation

In a discussion of learning from failed attempts and of [Code as Pixels](https://arxiv.org/abs/2612.17346) (Du et al., 2026), Qiu asked whether an agent could study how a model generates one particular image over repeated attempts. He raised a concern about inconsistent lighting when combining separately generated regions. A coding assistant suggested updating the controls while generating the image as a whole. Qiu asked to extend the process beyond two passes and to use enlarged regions to judge each attempt. For a street scene, he specified the view and required local inspection, leaving the choice of intervention to the agent.

The agent tried a local latent optimizer. Its run log and decision note record color artifacts around a menu and a sign. For the next attempt, it reduced the initial learning rate from 0.11 to 0.009, tightened the bound on each component of the latent displacement from 0.95 to 0.16 and added a loss for changes outside the target region. Both programs resumed from a saved state after update 26 of 28. Several settings changed together, so the trial cannot isolate the effect of any one change.

Later that evening, Qiu explicitly raised direct editing of latent values during denoising and authorized a parallel experiment that also allowed changes to intermediate activations. The earlier optimizer trial preceded that explicit authorization. Qiu subsequently proposed giving the agent freedom to design denoising procedures. Coding assistants contributed protocol suggestions, selected specific interventions and implemented the programs.

## 25 December 2026. Retaining the history of a request

Following a suggestion from a coding assistant, Qiu asked the experimental teams to keep each output, its program and the best candidate so far. He also proposed returning to the best program after repeated failures and checking corresponding regions of the source and candidate. These requests concerned how to investigate a single input. They did not prescribe a universal optimizer or a fixed number of trials.

## 27 and 28 December 2026. Defining the intervention boundary

One exploratory protocol allowed edited pixels to be fed back into generation. A subsequent instruction for a designated group of trials preserved inspection of decoded previews while excluding the use of edited pixels as generation inputs. These permissions varied during development.

## How to read the reported results

Section 3 defines the protocol for the paired evaluation. Each complete attempt begins from the same initial noise. Observations can motivate a new program, but a saved trajectory state or an edited preview cannot serve as input to the next attempt. The street-scene trials above are outside the paired benchmarks. The chart example in the paper shows how an agent revised its program under the evaluated rules after noticing stray marks in the margin.

The private correspondence and early development files are outside the submission. The dates reflect internal records and have no independent certification. The benchmark measurements and scripts are described separately in README.md.
