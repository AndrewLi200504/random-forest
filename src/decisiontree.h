#include <vector>
#include <memory>
#include <cmath>
#include <unordered_set>
#include <utility>
#include <iterator>
#include <random>
#include <algorithm>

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
    DecisionTree(std::vector<FeatureLabel> feature_labels, std::vector<double> mins, std::vector<double> maxes, std::mt19937 engine);
    void train(int bins, int width, int depth);
    Node* train_helper(int bins, int depth, int start, int end, const std::vector<int>& feat_inds, std::vector<FeatureLabel>& fls);
    int random_num_in_range(std::uniform_int_distribution<int>& distr);
    
    // Source - https://stackoverflow.com/a/35444081
    // Posted by Ami Tavory, modified by community. See post 'Timeline' for change history
    // Retrieved 2026-12-29, License - CC BY-SA 3.0

    // Samples randomly from (b, e) into o, n elements
    template<typename It, typename OutIt>
    void sample(It b, OutIt o, size_t n, int range)
    {
        std::uniform_int_distribution<int> distr(0, range);
        // Number of elements in range.
        // Generate n samples.
        for(size_t i = 0; i < n; ++i)
        {
            It it = b;
            // Move b iterator random number of steps forward.
            std::advance(it, random_num_in_range(distr));
            // Write into output
            *(o++) = *it;
        }
    }

    std::vector<FeatureLabel> get_feature_labels();
    int predict(std::vector<double> features);
    private:
    std::vector<Node*> random_forest; 
    std::vector<FeatureLabel> feature_labels;
    std::vector<double> mins;
    std::vector<double> maxes; 
    std::mt19937 engine;
    
};
