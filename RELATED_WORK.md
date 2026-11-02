# Related Work (draft section for the paper)

Use this as a starting draft. Only DMFL_Net has been checked against its paper (see the note below). Verify each citation's exact venue/year via
Google Scholar before submitting -- these summaries are based on paper
titles/abstracts and should be checked against the actual PDFs.

## Federated learning for chest X-ray diagnosis

Several recent works apply federated learning to chest X-ray classification,
but nearly all assume every client shares the same label space (i.e., every
hospital diagnoses the same set of conditions).

**DMFL_Net** (Malik, Naeem, Naqvi & Loh, *Sensors* 2023, 23(2):743, doi:10.3390/s23020743)
is a federated framework for classifying COVID-19 and other chest diseases from X-rays.
Verified from the paper: three clients and one server; six classes (COVID-19, lung cancer,
tuberculosis, pneumothorax, pneumonia, normal); about 17,017 public X-rays oversampled with
SMOTE to 42,000. Its aggregation uses client selection and time-based updates, and it is
compared against a "default FL" setting. **[VERIFY before citing]** The paper does not
explicitly say whether clients share one label set, and it does not describe its method as
FedAvg. Do not write that it "assumes a common label taxonomy" unless you confirm it in the
full text. Note also that the paper is internally inconsistent about its class count.

**[UNVERIFIED -- no specific paper identified yet] Federated Transfer Learning (FTL) for CXR classification** approaches
(e.g., work using MobileNet/ResNet backbones fine-tuned per client) apply
transfer learning locally before federated aggregation, improving
convergence speed and per-client accuracy. These works typically use
COVID-19 Radiography Database and pneumonia datasets similar to the ones
used here, but again assume shared labels across clients -- the aggregation
step operates over a single output head.

**Where this paper differs** **[VERIFY: this claim about prior work is not yet checked against each paper]**: we do not assume clients share a label space.
Client A (COVID-focused, 4-class) and Client B (general pneumonia triage,
2-class) reflect a realistic scenario where different healthcare sites
screen for different things. Our shared coarse head + personalized fine
head architecture is, to our knowledge, not addressed by the above works,
which either (a) force a single shared taxonomy across all clients, or
(b) use personalization layers only to handle non-IID *data distribution*
skew, not non-IID *label space* skew.

## Personalized federated learning

FedProx, Per-FedAvg, and related personalization methods address
statistical heterogeneity (non-IID data) by allowing client-specific model
components. Our fine-head personalization is inspired by this line of work,
but applies it specifically to resolve label-space heterogeneity rather
than only data-distribution skew -- the fine heads exist because clients
literally cannot share output classes, not just because their data
distributions differ.

## Multi-task and hierarchical label learning

Hierarchical/coarse-to-fine classification (predicting a coarse category
first, then a fine-grained label conditioned on or alongside it) is
established in general computer vision, and has been explored in medical
imaging for taxonomies like ICD hierarchies. Our contribution combines this
hierarchical idea with federated aggregation: only the coarse level is
federated (since it's common ground across clients), while the fine level
stays local and personalized.

## Positioning statement (for your intro/discussion)

> Prior federated learning approaches for chest X-ray diagnosis (e.g.,
> DMFL_Net, FTL-based CXR frameworks) assume a shared label taxonomy across
> all participating clients, limiting their applicability when hospitals or
> screening sites diagnose different, non-overlapping sets of conditions.
> We address this gap with a hierarchical architecture that aggregates only
> a shared coarse diagnostic head across clients via FedAvg, while keeping
> fine-grained, client-specific classification heads local and
> personalized -- enabling federated collaboration even when clients cannot
> agree on a common fine-grained label space.

## TODO before submission
- [ ] Verify exact DMFL_Net citation (authors, venue, year) via Google Scholar
- [ ] Verify exact FTL-CXR paper citation used earlier in this conversation
- [ ] Add 3-5 more recent (2024-2026) FL-healthcare survey citations for context
- [ ] Add citations for FedProx / Per-FedAvg (Li et al. 2020; Fallah et al. 2020)
- [ ] Check JHIR's reference formatting requirements (likely APA or similar)
