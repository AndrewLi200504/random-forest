#include "decisiontree.h"
DecisionTree::DecisionTree(std::vector<FeatureLabel> feature_labels, std::vector<double> mins, std::vector<double> maxes) {
    this->feature_labels = feature_labels;
    this->mins = mins;
    this->maxes = maxes;
    tree = nullptr;
}



std::vector<FeatureLabel> DecisionTree::get_feature_labels() {
   return feature_labels; 
}
double entropy(double pos, double total) {
    if (total <= 0 || pos <= 0 || pos >= total) return 0.0; 
    double p = pos / total;
    return -p * std::log(p) - (1 - p) * std::log(1 - p);
}

Node* DecisionTree::train_helper(int bins, int depth, int start, int end) {
    if (depth == 0 || end - start < 2) return nullptr;
    int total = end - start;
    int pos = 0;
    for (int l = start; l < end; l++) pos += feature_labels[l].label == 1;
    int majority_label = (pos > (total - pos)) ? 1 : 0; 
    if (pos == 0 || pos == total) return nullptr; // all features are 1 or all features are 0
    double parent = entropy(pos, total);
    double best_gain = 0.0;
    double best_thresh = 0.0;
    int best_feat = -1;
    int num_feats = feature_labels[start].features.size();
    for (int j = 0; j < num_feats; j++) {
        for (int k = 0; k < bins; k++) {
            double thresh = mins[j] + (maxes[j] - mins[j]) / bins * k;
            int yes = 0;
            int yes_pos = 0;
            for (int l = start; l < end; l++) {
                if (feature_labels[l].features[j] > thresh) {
                    yes++;
                    yes_pos += feature_labels[l].label == 1; // satisfies threshold and is positive (malignant)
                } 
            }
            int no = total - yes;
            if (yes == 0 || no == 0) continue; // split produces one empty subtree: skip
            double gain = parent - double(yes) / total * entropy(yes_pos, yes) - double(no) / total * entropy(pos - yes_pos, no);
            if (gain > best_gain) {
                best_gain = gain;
                best_feat = j;
                best_thresh = thresh;
            }
        }
    }
    if (best_feat < 0) return nullptr;  // no feature improves infogain
    auto mid_it = std::partition(
        feature_labels.begin() + start, feature_labels.begin() + end,
        [&](const FeatureLabel& fl) { return fl.features[best_feat] > best_thresh; }); // using best feature and best threshold, partition feat_labs
    int mid = mid_it - feature_labels.begin(); // get the distance between iterators (convert from iterator to index)
    Node* node = new Node(best_thresh, best_feat, majority_label);
    node->left = train_helper(bins, depth - 1, start, mid); // recursive splitting
    node->right = train_helper(bins, depth - 1, mid, end);
    return node; 
}

void DecisionTree::train(int bins, int depth, int start, int end) {
    tree = train_helper(bins, depth, start, end);
}
int predict_helper(Node* tree, std::vector<double> features) {
    if (tree == nullptr) {
        return -1;
    } else if (tree->left == nullptr && tree->right == nullptr) {
        return tree->majlab;
    } else if (tree->left == nullptr) {
        return predict_helper(tree->right, features); 
    } else if (tree->right == nullptr) {
        return predict_helper(tree->left, features); 
    } else {
        return (features[tree->feat] > tree->thresh) ? predict_helper(tree->left, features) : predict_helper(tree->right, features); 
    }
}
int DecisionTree::predict(std::vector<double> features) {
    return predict_helper(tree, features); 
}