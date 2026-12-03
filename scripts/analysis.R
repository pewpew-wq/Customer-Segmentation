# ==============================================================================
# Retail Analytics Capstone: Segmentation & Marketing Budget Allocation
# ==============================================================================

library(completejourney)
library(tidyverse)
library(tidymodels)
library(factoextra)
library(scales)
library(knitr)

set.seed(2026)

# 1. Load Data
data(demographics)
data(transactions_sample)
data(products)

# 2. Time-Based Split & Feature Engineering
data_year <- year(min(transactions_sample$transaction_timestamp))
cutoff_date <- as.POSIXct(paste0(data_year, "-10-01 00:00:00"), tz = "UTC")

tx_feature <- transactions_sample %>% filter(transaction_timestamp < cutoff_date)
tx_holdout <- transactions_sample %>% filter(transaction_timestamp >= cutoff_date)

holdout_outcomes <- tx_holdout %>% distinct(household_id) %>% mutate(retained = 1L)

tx_enriched <- tx_feature %>%
  left_join(products, by = "product_id") %>%
  mutate(
    total_discount = retail_disc + coupon_disc + coupon_match_disc,
    is_promo = if_else(total_discount > 0, 1, 0),
    is_private_brand = if_else(brand == "Private", 1, 0)
  )

baskets <- tx_enriched %>%
  group_by(household_id, basket_id) %>%
  summarise(
    basket_date = max(transaction_timestamp),
    basket_spend = sum(sales_value, na.rm = TRUE),
    basket_items = n(),
    basket_discount = sum(total_discount, na.rm = TRUE),
    .groups = "drop"
  )

rfm_features <- baskets %>%
  group_by(household_id) %>%
  summarise(
    recency = as.numeric(difftime(cutoff_date, max(basket_date), units = "days")),
    frequency = n_distinct(basket_id),
    monetary = sum(basket_spend, na.rm = TRUE),
    avg_basket = mean(basket_spend, na.rm = TRUE),
    promo_rate = mean(basket_discount > 0, na.rm = TRUE),
    .groups = "drop"
  )

product_features <- tx_enriched %>%
  group_by(household_id) %>%
  summarise(
    product_diversity = n_distinct(product_id),
    category_count = n_distinct(product_category, na.rm = TRUE),
    department_count = n_distinct(department, na.rm = TRUE),
    private_brand_share = mean(is_private_brand, na.rm = TRUE),
    .groups = "drop"
  )

# Safely handle demographic missingness and convert to character for recipes
demographics_clean <- demographics %>%
  mutate(
    income = as.character(income),
    age = as.character(age)
  )

customer_df <- rfm_features %>%
  left_join(product_features, by = "household_id") %>%
  left_join(demographics_clean, by = "household_id") %>%
  left_join(holdout_outcomes, by = "household_id") %>%
  mutate(
    retained = replace_na(retained, 0L),
    retained_fct = factor(retained, levels = c(0, 1), labels = c("Churned", "Retained")),
    has_demographics = if_else(!is.na(age), 1L, 0L),
    income = replace_na(income, "Unknown"),
    age = replace_na(age, "Unknown")
  )

# 3. PCA & K-Means Clustering
cluster_vars <- customer_df %>%
  select(household_id, recency, frequency, monetary, avg_basket, promo_rate, product_diversity, category_count, department_count, private_brand_share) %>%
  mutate(
    log_recency = log1p(recency),
    log_frequency = log1p(frequency),
    log_monetary = log1p(monetary),
    log_avg_basket = log1p(avg_basket),
    log_diversity = log1p(product_diversity)
  )

pca_input <- cluster_vars %>%
  select(log_recency, log_frequency, log_monetary, log_avg_basket, promo_rate, log_diversity, category_count, private_brand_share) %>%
  mutate(across(everything(), ~ replace_na(., median(., na.rm = TRUE))))

pca_scaled <- scale(pca_input)
pca_res <- prcomp(pca_scaled, center = FALSE, scale. = FALSE)

optimal_k <- 4
km_res <- kmeans(pca_scaled, centers = optimal_k, nstart = 25, iter.max = 100)
customer_df <- customer_df %>% 
  mutate(
    cluster = factor(km_res$cluster),
    segment_name = case_when(
      cluster == "1" ~ "1. High-Value Core Loyalists",
      cluster == "2" ~ "2. Promotion-Driven Growth",
      cluster == "3" ~ "3. Occasional Big-Basket",
      cluster == "4" ~ "4. Lapsed / Low-Engagement",
      TRUE ~ "Other"
    )
  )

# 4. Supervised Logistic Regression
data_split <- initial_split(customer_df, prop = 0.75, strata = retained_fct)
train_data <- training(data_split)
test_data  <- testing(data_split)

retention_recipe <- recipe(
  retained_fct ~ recency + frequency + monetary + avg_basket +
    promo_rate + product_diversity + category_count +
    private_brand_share + segment_name + has_demographics + income + age,
  data = train_data
) %>%
  step_log(recency, frequency, monetary, avg_basket, product_diversity, offset = 1) %>%
  step_dummy(all_nominal_predictors(), -all_outcomes()) %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())

log_spec <- logistic_reg() %>% set_engine("glm") %>% set_mode("classification")
log_workflow <- workflow() %>% add_recipe(retention_recipe) %>% add_model(log_spec)
log_fit <- fit(log_workflow, data = train_data)

print("Analysis completed")
