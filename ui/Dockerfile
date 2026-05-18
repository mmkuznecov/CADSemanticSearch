# Two-stage UI image: node builds the static bundle, nginx serves it.
# Build context is ui/ (set in docker-compose.yml).

FROM node:20-alpine AS build
WORKDIR /ui
COPY package.json package-lock.json* ./
RUN npm install
COPY . .
RUN npm run build

FROM nginx:1.27-alpine
COPY --from=build /ui/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
