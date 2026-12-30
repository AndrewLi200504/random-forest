#include "decisiontree.h"
DecisionTree::DecisionTree(std::vector<FeatureLabel> feature_labels, std::vector<double> mins, std::vector<double> maxes, std::mt19937 engine) {
    this->feature_labels = feature_labels;
    this->mins = mins;
    this->maxes = maxes;
    this->engine = engine; 
}



std::vector<FeatureLabel> DecisionTree::get_feature_labels() {
   return feature_labels; 
}
double entropy(double pos, double total) {
    if (total <= 0 || pos <= 0 || pos >= total) return 0.0; 
    double p = pos / total;
    return -p * std::log(p) - (1 - p) * std::log(1 - p);
}

Node* DecisionTree::train_helper(int bins, int depth, int start, int end, const std::vector<int>& feat_inds, std::vector<FeatureLabel>& fls) {
    if (depth == 0 || end - start < 2) return nullptr;
    int total = end - start;
    int pos = 0;
    for (int l = start; l < end; l++) pos += fls[l].label == 1;
    int majority_label = (pos > (total - pos)) ? 1 : 0; 
    if (pos == 0 || pos == total) return nullptr; // all features are 1 or all features are 0
    double parent = entropy(pos, total);
    double best_gain = 0.0;
    double best_thresh = 0.0;
    int best_feat = -1;
    int num_feats = feat_inds.size();
    for (int j = 0; j < num_feats; j++) {
        for (int k = 0; k < bins; k++) {
            double thresh = mins[feat_inds[j]] + (maxes[feat_inds[j]] - mins[feat_inds[j]]) / bins * k;
            int yes = 0;
            int yes_pos = 0;
            for (int l = start; l < end; l++) {
                if (fls[l].features[feat_inds[j]] > thresh) {
                    yes++;
                    yes_pos += fls[l].label == 1; // satisfies threshold and is positive (malignant)
                } 
            }
            int no = total - yes;
            if (yes == 0 || no == 0) continue; // split produces one empty subtree: skip
            double gain = parent - double(yes) / total * entropy(yes_pos, yes) - double(no) / total * entropy(pos - yes_pos, no);
            if (gain > best_gain) {
                best_gain = gain;
                best_feat = feat_inds[j];
                best_thresh = thresh;
            }
        }
    }
    if (best_feat < 0) return nullptr;  // no feature improves infogain
    auto mid_it = std::partition(
        fls.begin() + start, fls.begin() + end,
        [&](const FeatureLabel& fl) { return fl.features[best_feat] > best_thresh; }); // using best feature and best threshold, partition feat_labs
    int mid = mid_it - fls.begin(); // get the distance between iterators (convert from iterator to index)
    Node* node = new Node(best_thresh, best_feat, majority_label);
    node->left = train_helper(bins, depth - 1, start, mid, feat_inds, fls); // recursive splitting
    node->right = train_helper(bins, depth - 1, mid, end, feat_inds, fls);
    return node; 
}
int DecisionTree::random_num_in_range(std::uniform_int_distribution<int>& distr) {
    return distr(engine);
}




void DecisionTree::train(int bins, int width, int depth) {
    random_forest.resize(width);
    //int num_feats = std::ceil(std::sqrt(feature_labels[0].features.size()));
    int num_feats = feature_labels[0].features.size();
    std::vector<int> full_feat_inds(feature_labels[0].features.size());
    std::iota(full_feat_inds.begin(), full_feat_inds.end(), 0);
    for (int i = 0; i < width; i++) {
        std::shuffle(full_feat_inds.begin(), full_feat_inds.end(), engine);
        std::vector<int> feat_inds(full_feat_inds.begin(), full_feat_inds.begin() + num_feats);
        
        std::vector<FeatureLabel> bootstrap; 
        sample(feature_labels.begin(), back_inserter(bootstrap), feature_labels.size(), feature_labels.size() - 1); 
        random_forest[i] = train_helper(bins, depth, 0, bootstrap.size(), feat_inds, bootstrap);
    }
}
int predict_helper(Node* tree, std::vector<double> features) {
    if (tree->left == nullptr && tree->right == nullptr) {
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
    int ones = 0;
    for (Node* tree : random_forest) {
        ones += (predict_helper(tree, features) == 1); 
    }
    if (ones > random_forest.size() / 2) {
        return 1;
    } else {
        return 0;
    }
}