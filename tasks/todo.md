# OptiPrice India — Task Tracker

## Phase 0: Scaffolding
- [x] Create directory structure
- [x] Create config files (.streamlit/config.toml, requirements.txt, .gitignore)
- [x] Define PricingResult and GreeksResult dataclasses
- [x] Create config.py with all constants
- [x] Create styles.py with CSS injection
- [x] Create minimal app.py
- [x] Verify: streamlit run app.py shows dark-themed page

## Phase 1: Data Layer
- [x] Create data/nifty50.csv
- [x] Implement src/data/nifty500.py (search + load)
- [x] Implement src/data/yahoo_fetcher.py
- [x] Implement src/data/option_chain.py
- [x] Implement src/ui/search.py
- [x] Implement src/ui/sidebar.py (stock selection)
- [x] Implement src/ui/components.py (stock info card)
- [x] Wire into app.py

## Phase 2: Black-Scholes + Options Config UI
- [x] Implement src/models/black_scholes.py
- [x] Implement src/utils/math_utils.py
- [x] Complete src/ui/sidebar.py (options config)
- [x] Create src/ui/charts.py (price comparison bar)
- [x] Add price cards and Greeks table to components.py
- [x] Write tests/test_black_scholes.py
- [x] Wire into app.py

## Phase 3: Bayesian Binomial Tree
- [x] Implement src/models/bayesian_tree.py
- [x] Add posterior histogram and convergence plot to charts.py
- [x] Add Greeks radar chart to charts.py
- [x] Write tests/test_bayesian_tree.py
- [x] Wire into app.py

## Phase 4: Heston + Neural Ensemble
- [ ] Implement src/models/heston.py
- [ ] Implement src/models/neural_ensemble.py
- [ ] Add compute_rsi and compute_vol_ratio to math_utils.py
- [ ] Implement src/utils/cache.py
- [ ] Write tests/test_neural_ensemble.py
- [ ] Wire into app.py with GPU toggle

## Phase 5: Full Visualization Suite
- [ ] Price vs. Strike curve
- [ ] Sensitivity tornado chart
- [ ] Volatility surface heatmap
- [ ] Ensemble disagreement plot
- [ ] Confidence meter component
- [ ] Market context component
- [ ] Tabbed layout in app.py

## Phase 6: Polish & Testing
- [ ] Error handling sweep
- [ ] Loading states
- [ ] Tooltips on all parameters
- [ ] Complete test suite
- [ ] Performance optimization
- [ ] Final verification
