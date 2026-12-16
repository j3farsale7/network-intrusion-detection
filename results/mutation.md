# Bug injection results

20 of 20 injected bugs were caught by the test suite.

| Injected bug | File | Caught | First failing test |
|---|---|---|---|
| Gini uses p instead of p squared | ids/tree.py | yes | test_forest.py::test_trees_differ |
| Threshold at the left value, not the midpoint | ids/tree.py | yes | test_tree_reference.py::test_ties_are_rare |
| Query equal to a threshold goes right | ids/tree.py | yes | test_tree_reference.py::test_value_equal_to_threshold_goes_left |
| Split score forgets the right child | ids/tree.py | yes | test_forest.py::test_accuracy_close_to_scikit_learn[1] |
| min_samples_leaf off by one | ids/tree.py | yes | test_tree_reference.py::test_tree_matches_scikit_learn[0] |
| Duplicate values not merged | ids/tree.py | yes | test_tree_reference.py::test_tree_matches_scikit_learn[0] |
| max_depth check off by one | ids/tree.py | yes | test_tree_reference.py::test_tree_matches_scikit_learn[1] |
| Constant features counted as visited | ids/tree.py | yes | test_tree_reference.py::test_constant_features_do_not_use_up_the_feature_budget |
| Children swapped at prediction | ids/tree.py | yes | test_forest.py::test_accuracy_close_to_scikit_learn[0] |
| Bootstrap without replacement | ids/forest.py | yes | test_forest.py::test_bootstrap_draws_with_replacement |
| Forest uses only the first tree | ids/forest.py | yes | test_forest.py::test_accuracy_close_to_scikit_learn[0] |
| Confusion matrix transposed | ids/metrics.py | yes | test_metrics_reference.py::test_multiclass_metrics[0] |
| Precision divides by actual positives | ids/metrics.py | yes | test_metrics_reference.py::test_multiclass_metrics[0] |
| ROC ignores tied scores | ids/metrics.py | yes | test_metrics_reference.py::test_roc_with_ties[0] |
| False alarm rate uses the wrong denominator | ids/metrics.py | yes | test_metrics_reference.py::test_binary_rates_hand_example |
| Unknown category mapped to the first value | ids/features.py | yes | test_features.py::test_matches_scikit_learn_one_hot |
| Encoder refits on the data it transforms | ids/features.py | yes | test_features.py::test_matches_scikit_learn_one_hot |
| Wrong attack category for neptune | ids/data.py | yes | test_data.py::test_parse_shapes_and_labels |
| Server sends P(normal) instead of the attack score | ids/server.py | yes | test_server.py::test_stream_scores_match_model |
| Server replay does not wrap around | ids/server.py | yes | test_server.py::test_stream_scores_match_model |
