#include <fstream>
#include <string>
#include <iostream>
#include <ios>
#include <sstream>
#include <algorithm>
#include <random>
#include <stdexcept>
#include "decisiontree.h"
std::vector<std::vector<std::string>> read_dataset() {
    std::ifstream fin("KNNAlgorithmDataset.csv");
    if (!fin) throw std::runtime_error("cannot open KNNAlgorithmDataset.csv"); 

    std::vector<std::vector<std::string>> rows;
    std::string line, word;

    std::getline(fin, line);  

    while (std::getline(fin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        std::vector<std::string> row;
        std::stringstream s(line);
        while (std::getline(s, word, ',')) row.push_back(word);
        rows.push_back(std::move(row));
    }
    return rows;
}
struct ShuffleResult {
    std::vector<std::vector<std::string>> train;
    std::vector<std::vector<std::string>> test;
};
ShuffleResult shuffle(std::vector<std::vector<std::string>> data) {
    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(data.begin(), data.end(), g);
    size_t train_size = static_cast<size_t>(data.size() * 0.8);
    return {
        std::vector<std::vector<std::string>>(data.begin(), data.begin() + train_size),
        std::vector<std::vector<std::string>>(data.begin() + train_size, data.end())
    };
}

struct PreprocessResult {
    std::vector<FeatureLabel> feature_labels;
    std::vector<double> mins;
    std::vector<double> maxes;
};

PreprocessResult preprocess(std::vector<std::vector<std::string>> data) {
    std::vector<FeatureLabel> featurelabels;
    std::vector<double> mins(data[0].size() - 2, std::numeric_limits<double>::infinity());
    std::vector<double> maxes(data[0].size() - 2, -std::numeric_limits<double>::infinity());

    for (const std::vector<std::string>& row : data) {
        
        int i = 0;
        int label = 0;
        std::vector<double> features;
        for (const std::string& word: row) {
            if (word.empty()) continue;
            if (i == 1) {
                if (word[0] == 'M') {
                    label = 1;
                }
            } else if (i > 1) {
                double curr_feat = stod(word);
                features.push_back(curr_feat);
                mins[i - 2] = (curr_feat < mins[i - 2]) ? curr_feat : mins[i - 2];
                maxes[i - 2] = (curr_feat > maxes[i - 2]) ? curr_feat : maxes[i - 2];
            }
            i++;
        }
        featurelabels.push_back({features, label});   
    }
    return {featurelabels, mins, maxes};
}

double eval_acc(std::vector<FeatureLabel>& test_fls, DecisionTree dt) {
    int correct = 0;
    for (const FeatureLabel& test_fl : test_fls) {
        correct += (dt.predict(test_fl.features) == test_fl.label);
    }
    return double(correct) / test_fls.size();
}
int main() {
    std::vector<std::vector<std::string>> data = read_dataset();
    ShuffleResult res = shuffle(data);
    PreprocessResult train = preprocess(res.train);
    DecisionTree dt = DecisionTree(train.feature_labels, train.mins, train.maxes);
    dt.train(100, 50, 0, train.feature_labels.size());
    PreprocessResult test = preprocess(res.test);
    std::cout << eval_acc(test.feature_labels, dt) << std::endl; 
}