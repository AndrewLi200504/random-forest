#include <vector>
#include <memory>
#include <cmath>
#include <unordered_set>
#include <utility>
struct FeatureLabel {
    std::vector<double> features;
    int label;
};
struct Node {
    Node* left; 
    Node* right; 
    double thresh; 
    int feat; 
    int majlab; 
    Node(double thresh, int feat, int majlab) : left(nullptr), right(nullptr), thresh(thresh), feat(feat), majlab(majlab) {}
    
}; 
class DecisionTree {
    public:
    DecisionTree(std::vector<FeatureLabel> feature_labels, std::vector<double> mins, std::vector<double> maxes);
    void train(int bins, int depth, int start, int end);
    Node* train_helper(int bins, int depth, int start, int end);

    std::vector<FeatureLabel> get_feature_labels();
    int predict(std::vector<double> features);
    private:
    Node* tree; 
    std::vector<FeatureLabel> feature_labels;
    std::vector<double> mins;
    std::vector<double> maxes; 
    
};
